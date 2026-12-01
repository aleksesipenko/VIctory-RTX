//! Opt-in native RT (`VICTORY_NATIVE_RT=1`): the title's ray-tracing structure
//! views in a host heap. A title RTAS record may keep the same guest address
//! for many native TLAS generations, so the slots holding one are pointed at
//! the newest ready generation before each submission
//! ([`HostHeap::refresh_native_slots`]). Adapted from aleksesipenko/VIctory-RTX
//! `descriptor/host/native.rs` (GPL-3.0); kept as a plain map here (that fork
//! also keeps a bitset of the member slots).
use super::{HostHeap, View, native_tlas, tlas_srv};
use crate::dxr::Sidecar;
use std::{collections::BTreeMap, sync::Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The slots holding a native TLAS view, and the guest address each names.
#[derive(Default)]
pub(super) struct Slots {
    guests: Mutex<BTreeMap<u32, u64>>,
}

impl Slots {
    fn held(&self) -> std::sync::MutexGuard<'_, BTreeMap<u32, u64>> {
        self.guests.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn forget(&self, index: u32) {
        self.held().remove(&index);
    }

    pub(super) fn release(&self, first: u32, end: u32) {
        self.held().retain(|&i, _| !(first..end).contains(&i));
    }
}

impl HostHeap {
    /// Opt-in native RT hit normals: the table of instance tables by slot
    /// (`victory_shader::emit::SLOT_HIT_TABLES`) and its address; made with
    /// every dword "none" by the first that asks (a TLAS view kept in a
    /// slot, or a draw binding it).
    pub(crate) fn hit_tables(&self) -> Option<(&ID3D12Resource, u64)> {
        let made = self.hit_tables.get_or_init(|| {
            if self.sampler {
                return None;
            }
            let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 4;
            let (buffer, data) = crate::host::host()?.upload_buffer(bytes)?;
            // SAFETY: the buffer's whole mapping; a live buffer.
            let gpu = unsafe {
                std::ptr::write_bytes(data, 0xff, bytes as usize);
                buffer.GetGPUVirtualAddress()
            };
            crate::host::name(&buffer, || "hit normal instance tables by view heap slot".to_owned());
            Some((buffer, gpu, data as usize))
        });
        made.as_ref().map(|(buffer, gpu, _)| (buffer, *gpu))
    }

    /// Slot `index` now holds the descriptor of the native TLAS in `tlas`
    /// (`None`: of none): its dword of [`HostHeap::hit_tables`] names that
    /// TLAS's instance table. Written where the descriptor is, under the
    /// same lock and at the same point of the submission order.
    fn write_hit_table(&self, index: u32, tlas: Option<&ID3D12Resource>) {
        if self.hit_tables().is_some()
            && let Some(Some((_, _, data))) = self.hit_tables.get()
            && index < victory_shader::emit::SLOT_STRIDES_COUNT
        {
            let word = tlas.map_or(crate::dxr::NO_HIT_TABLE, crate::dxr::hit_table_of);
            // SAFETY: inside the mapping; one aligned dword (as `write_stride`).
            unsafe { (*data as *mut u32).add(index as usize).write_volatile(word) };
        }
    }

    /// [`HostHeap::keep`] of a slot made from `view`: a native TLAS view is
    /// also noted for [`HostHeap::refresh_native_slots`].
    pub(super) fn keep_view(&self, index: u32, view: &View, resource: Option<ID3D12Resource>) {
        if let Some(old) = self.replace_kept_view(index, view, resource) {
            crate::host::retire_resource(old);
        }
    }

    /// [`HostHeap::replace_kept`] of a slot made from `view` (the old resource
    /// for the caller to retire): a native TLAS view is also noted for
    /// [`HostHeap::refresh_native_slots`].
    pub(super) fn replace_kept_view(
        &self,
        index: u32,
        view: &View,
        resource: Option<ID3D12Resource>,
    ) -> Option<ID3D12Resource> {
        // Hit normals: the slot's dword follows its descriptor (made just now).
        if native_tlas(view).is_some() && crate::dxr::normals_requested() {
            self.write_hit_table(index, resource.as_ref());
        }
        if resource.is_some()
            && let Some(guest) = native_tlas(view)
            && guest != 0
        {
            let slots = self.native_slots.get_or_init(Slots::default);
            let mut m = slots.held();
            let old = self.replace_kept_only(index, resource);
            m.insert(index, guest);
            old
        } else {
            self.replace_kept(index, resource)
        }
    }

    /// [`HostHeap::replace_kept_view`] borrowing `resource` (no clone unless
    /// the view is a native TLAS one).
    pub(super) fn replace_kept_ref_view(
        &self,
        index: u32,
        view: &View,
        resource: Option<&ID3D12Resource>,
    ) -> Option<ID3D12Resource> {
        if native_tlas(view).is_some() {
            self.replace_kept_view(index, view, resource.cloned())
        } else {
            self.replace_kept_ref(index, resource)
        }
    }

    /// Called only under the host submission lock. A production worker can install
    /// a new guest record, but cannot advance an existing record's native generation.
    pub(crate) fn refresh_native_slots(&self, side: &Sidecar, fenced: &mut bool) {
        let Some(slots) = self.native_slots.get() else {
            return;
        };
        let slots_to_check: Vec<_> = slots.held().iter().map(|(&i, &k)| (i, k)).collect();
        for (index, guest) in slots_to_check {
            let (target, pending) = side.slot_target(guest);
            if !pending && self.kept_in(index).as_ref() == Some(&target) {
                continue;
            }
            if !*fenced {
                side.finish_slot_readers();
                *fenced = true;
            }
            let _held = self.made.lock(index);
            let m = slots.held();
            if m.get(&index) != Some(&guest) {
                continue;
            }
            let (target, _) = side.slot_target(guest);
            if self.kept_in(index).as_ref() == Some(&target) {
                continue;
            }
            let Some(host) = crate::host::host() else { return };
            let at = self.at(index);
            tlas_srv(&host.device, &target, at);
            self.put(index);
            // Hit normals: the slot's dword changes with its descriptor (the
            // card is past every list sent: `finish_slot_readers` above).
            if crate::dxr::normals_requested() {
                self.write_hit_table(index, Some(&target));
            }
            self.keep_resource(index, Some(target));
        }
    }
}
