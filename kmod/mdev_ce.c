// SPDX-License-Identifier: MIT
/*
 * mdev_ce.c - Host-owned immutable physical-CE shadow path, legacy CE GPFIFO/pre-copy/drain, and fence retirement.
 */

#include "vgpu_rs_mdev_internal.h"

static int mdev_ce_rw_va(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			 u64 va, void *buf, size_t len, bool write);
static u32 mdev_reap_shadow_chan_locked(struct vgpu_rs_mdev *m,
					struct vgpu_guest_chan *ch);

bool mdev_push_pending_fence(struct vgpu_rs_mdev *m, u32 chan_idx,
				    u64 chan_incarnation, u64 uaddr,
				    bool userd_sys, u32 entries, u32 put_target,
				    bool sem_valid, u64 sem_pa, bool sem_sys,
				    u32 sem_val, bool dirty_full,
				    const u64 *pages, u32 page_cnt,
				    u64 overlay_seq, bool unapplied_pt)
{
	struct vgpu_pending_fence pf;
	uint32_t slot = 0u;
	u32 k;

	lockdep_assert_held(&m->chan_lock);
	if (!m->fence_q)
		return false;
	memset(&pf, 0, sizeof(pf));
	pf.active = 1u;
	pf.chan_idx = chan_idx;
	pf.chan_incarnation = chan_incarnation;
	pf.uaddr = uaddr;
	pf.userd_is_sys = userd_sys ? 1u : 0u;
	pf.gp_entries = entries ? entries : 1024u;
	pf.put_target = put_target;
	pf.sem_valid = sem_valid ? 1u : 0u;
	pf.sem_pa = sem_pa;
	pf.sem_is_sys = sem_sys ? 1u : 0u;
	pf.sem_val = sem_val;
	if (dirty_full || page_cnt > VGPU_FENCE_MAX_DIRTY_PAGES) {
		pf.dirty_full = 1u;
		pf.dirty_cnt = 0u;
	} else {
		pf.dirty_full = 0u;
		pf.dirty_cnt = page_cnt;
		for (k = 0; k < page_cnt; k++)
			pf.dirty_pages[k] = pages[k];
	}
	if (vgpu_fence_queue_push(m->fence_q, &pf, &slot) == VGPU_OK) {
		if (slot < ARRAY_SIZE(m->fence_overlay_seq)) {
			m->fence_overlay_seq[slot] = overlay_seq;
			m->fence_unapplied_pt[slot] = unapplied_pt;
		}
		return true;
	}
	/* Queue full: try retiring completed entries first, then retry once (Astra #9). */
	if (mdev_retire_completed_fences_locked(m) &&
	    vgpu_fence_queue_push(m->fence_q, &pf, &slot) == VGPU_OK) {
		if (slot < ARRAY_SIZE(m->fence_overlay_seq)) {
			m->fence_overlay_seq[slot] = overlay_seq;
			m->fence_unapplied_pt[slot] = unapplied_pt;
		}
		return true;
	}
	return false;
}

static void mdev_shadow_record_stats_locked(struct vgpu_rs_mdev *m,
					    const struct vgpu_ce_shadow_chan *sc)
{
	struct vgpu_ce_shadow_stats st;

	if (!m || !sc || !sc->ring)
		return;
	if (vgpu_ce_shadow_stats_v1(sc->ring, &st) != VGPU_OK)
		return;
	m->prof_shadow_copied_bytes += st.total_copied_bytes;
	m->prof_shadow_stalls += st.total_stalls;
	if (st.peak_pb_used_dw > m->prof_shadow_peak_pb_dw)
		m->prof_shadow_peak_pb_dw = st.peak_pb_used_dw;
	if (st.peak_gpe_used > m->prof_shadow_peak_gpe)
		m->prof_shadow_peak_gpe = st.peak_gpe_used;
}

void mdev_shadow_clear_hw_maps(struct vgpu_ce_shadow_chan *sc)
{
	if (!sc)
		return;
	if (sc->shared_pd0_cpu && sc->slot < VGPU_CE_SHADOW_SLOT_COUNT) {
		WRITE_ONCE(sc->shared_pd0_cpu[sc->slot * 2u], 0ULL);
		WRITE_ONCE(sc->shared_pd0_cpu[sc->slot * 2u + 1u], 0ULL);
	}
	sc->shared_pd0_cpu = NULL;
	if (sc->priv_pd4_cpu)
		memset(sc->priv_pd4_cpu, 0, PAGE_SIZE);
	if (sc->priv_pd3_cpu)
		memset(sc->priv_pd3_cpu, 0, PAGE_SIZE);
	if (sc->priv_pt_cpu)
		memset(sc->priv_pt_cpu, 0, PAGE_SIZE);
	if (sc->hw_inst_cpu)
		memset((u8 *)sc->hw_inst_cpu + 0x200u, 0, 8u);
	sc->installed_root_dma = 0ULL;
	sc->priv_vas_installed = false;
}

void mdev_note_unresolved_shadow_stats_locked(struct vgpu_rs_mdev *m)
{
	struct vgpu_ce_shadow_chan *sc;
	u32 cnt = 0;
	size_t bytes = 0;

	lockdep_assert_held(&m->chan_lock);
	list_for_each_entry(sc, &m->shadow_unresolved_free, lnode) {
		cnt++;
		bytes += sc->total_dma_bytes;
	}
	vgpu_fault_note_unresolved_shadow(cnt, bytes);
}

void mdev_detach_chan_shadow_locked(struct vgpu_rs_mdev *m,
					   struct vgpu_guest_chan *ch,
					   bool fw_confirmed)
{
	struct vgpu_ce_shadow_chan *sc;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->shadow)
		return;
	sc = ch->shadow;
	ch->shadow = NULL;
	ch->is_shadowed = false;
	mdev_shadow_record_stats_locked(m, sc);
	mdev_shadow_clear_hw_maps(sc);
	sc->fw_unresolved = !fw_confirmed;
	if (fw_confirmed)
		list_add_tail(&sc->lnode, &m->shadow_confirmed_free);
	else
		list_add_tail(&sc->lnode, &m->shadow_unresolved_free);
	mdev_note_unresolved_shadow_stats_locked(m);
}

void mdev_revoke_shadows_locked(struct vgpu_rs_mdev *m, bool revoke_active_shadows)
{
	struct vgpu_ce_shadow_chan *sc;
	struct vgpu_pt_node *pt;
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	lockdep_assert_held(&m->pt_lock);
	list_for_each_entry(pt, &m->pt_list, lnode) {
		if (!pt->priv_vas_installed)
			continue;
		if (revoke_active_shadows) {
			if (pt->priv_pd4_cpu)
				memset(pt->priv_pd4_cpu, 0, PAGE_SIZE);
			if (pt->priv_pd3_cpu)
				memset(pt->priv_pd3_cpu, 0, PAGE_SIZE);
			if (pt->priv_pd2_cpu)
				memset(pt->priv_pd2_cpu, 0, PAGE_SIZE);
			if (pt->priv_pd1_cpu)
				memset(pt->priv_pd1_cpu, 0, PAGE_SIZE);
			pt->priv_vas_installed = false;
		} else {
			vgpu_ce_shadow_clear_shared_guest_vas(pt->priv_is_v3,
							      pt->priv_pd4_cpu,
							      pt->priv_pd3_cpu,
							      pt->priv_pd2_cpu,
							      pt->priv_pd1_cpu);
			pt->priv_last_gen = 0ULL;
		}
	}
	if (revoke_active_shadows && m->shadow_pd0_cpu)
		memset(m->shadow_pd0_cpu, 0, PAGE_SIZE);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (!m->chans[ci].shadow)
			continue;
		if (revoke_active_shadows)
			mdev_shadow_clear_hw_maps(m->chans[ci].shadow);
		else
			vgpu_ce_shadow_clear_guest_vas(m->chans[ci].shadow);
	}
	list_for_each_entry(sc, &m->shadow_confirmed_free, lnode)
		mdev_shadow_clear_hw_maps(sc);
	list_for_each_entry(sc, &m->shadow_unresolved_free, lnode)
		mdev_shadow_clear_hw_maps(sc);
	dma_wmb();
}

static void mdev_dispose_shadow_list_locked(struct vgpu_rs_mdev *m,
					    struct list_head *head,
					    bool allow_dma_release,
					    bool owner_ok)
{
	struct vgpu_ce_shadow_chan *sc, *sc_tmp;
	size_t retained = 0;

	lockdep_assert_held(&m->chan_lock);
	list_for_each_entry_safe(sc, sc_tmp, head, lnode) {
		list_del_init(&sc->lnode);
		if (allow_dma_release) {
			u32 slot = sc->slot;
			vgpu_ce_shadow_free_isolated(sc);
			if (slot < VGPU_CE_SHADOW_SLOT_COUNT)
				clear_bit(slot, m->shadow_slot_bm);
		} else {
			retained += sc->total_dma_bytes;
			if (owner_ok)
				vgpu_ce_shadow_quarantine_handoff(sc);
		}
	}
	if (retained > m->prof_shadow_max_retained_bytes)
		m->prof_shadow_max_retained_bytes = retained;
}

void mdev_dispose_confirmed_shadows_locked(struct vgpu_rs_mdev *m,
						  bool allow_dma_release,
						  bool owner_ok)
{
	mdev_dispose_shadow_list_locked(m, &m->shadow_confirmed_free,
					allow_dma_release, owner_ok);
	mdev_note_unresolved_shadow_stats_locked(m);
}

void mdev_dispose_all_shadows_locked(struct vgpu_rs_mdev *m,
					    bool allow_dma_release,
					    bool owner_ok)
{
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].shadow)
			mdev_detach_chan_shadow_locked(m, &m->chans[ci], allow_dma_release);
	}
	mdev_dispose_shadow_list_locked(m, &m->shadow_confirmed_free,
					allow_dma_release, owner_ok);
	mdev_dispose_shadow_list_locked(m, &m->shadow_unresolved_free,
					allow_dma_release, owner_ok);
	mdev_note_unresolved_shadow_stats_locked(m);
}

bool mdev_has_any_shadow_locked(struct vgpu_rs_mdev *m)
{
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	if (!list_empty(&m->shadow_confirmed_free) ||
	    !list_empty(&m->shadow_unresolved_free))
		return true;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].shadow)
			return true;
	}
	return false;
}

static void mdev_chan_note_ce_dirty_page(struct vgpu_guest_chan *ch, u64 pg)
{
	u32 i;

	if (ch->ce_dirty_full)
		return;
	for (i = 0; i < ch->ce_dirty_cnt; i++) {
		if (ch->ce_dirty_pages[i] == pg)
			return;
	}
	if (ch->ce_dirty_cnt < ARRAY_SIZE(ch->ce_dirty_pages))
		ch->ce_dirty_pages[ch->ce_dirty_cnt++] = pg;
	else
		ch->ce_dirty_full = true;
}

/* Wait for any in-flight CE VRAM PT write (from kernel RM is_phys_ce or UVM
 * 0xcaf0xxxx CE channels) to finish on the GPU Copy Engine and re-mark its
 * exact target pages dirty before mirroring. Prefers polling the batch's actual
 * hardware SEMAPHORE_RELEASE word (written after CE DMA + MEMBAR commits to VRAM),
 * falling back to USERD.gp_get when no semaphore is present. */
/* Unified chan_lock-held live-overlay retirement helper (Astra R9 #8):
 * Detaches `owner_seq` under chan_lock -> pt_lock, advances mirror_epoch, marks
 * mmu_flush_pending + pt_vram_dirty, and optionally increments ce_reconcile_pending
 * (when called outside mdev_sync_all_vas) so NO doorbell can pass commit against
 * a pre-detachment mirror across waiter, drain, or fence retirement paths. */
static void mdev_retire_overlay_locked(struct vgpu_rs_mdev *m, u64 owner_seq,
				       bool bump_reconcile)
{
	lockdep_assert_held(&m->chan_lock);
	if (owner_seq)
		mdev_detach_ce_pre_overlays(m, owner_seq);
	m->mirror_epoch++;
	m->mmu_flush_pending = true;
	atomic_set(&m->pt_vram_dirty, 1);
	if (bump_reconcile)
		m->ce_reconcile_pending++;
}


/* Single chan_lock-held dirty-owner retirement rule shared by drain, waiter,
 * and doorbell re-entry (Astra PR #4 Round-3 #3):
 * Consumes an active dirty owner EXACTLY ONCE, takes BOTH the overlay AND
 * unapplied-PT reconciliation obligations, marks dirty pages/BAR1, and bumps
 * ce_reconcile_pending BEFORE clearing ce_dirty_state.
 * Returns true iff the caller now owns 1 ce_reconcile_pending claim and MUST
 * complete VAS reconciliation (either via mdev_finish_ce_reconcile after
 * dropping chan_lock, or inline inside mdev_sync_all_vas). */
bool mdev_consume_completed_dirty_owner_locked(struct vgpu_rs_mdev *m,
						      struct vgpu_guest_chan *ch,
						      bool extra_unapplied_pt)
{
	u32 j;
	bool unapplied;
	bool need_rec;
	u64 owned_ov;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->active || ch->ce_dirty_state == 0u)
		return false;

	unapplied = ch->ce_dirty_unapplied_pt || extra_unapplied_pt;
	owned_ov = ch->ce_dirty_overlay_seq;
	if (unapplied) {
		if (ch->ce_dirty_full) {
			mdev_mark_pt_full_resync(m);
		} else {
			for (j = 0; j < ch->ce_dirty_cnt; j++)
				mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
		}
	}
	if (ch->ce_dirty_bar) {
		atomic_inc(&m->bar_tlb_gen);
		mdev_bar1_mark_dirty(m);
	}
	need_rec = (owned_ov != 0ULL) || unapplied;
	if (need_rec)
		mdev_retire_overlay_locked(m, owned_ov, true);

	ch->ce_dirty_overlay_seq = 0ULL;
	ch->ce_dirty_unapplied_pt = false;
	ch->ce_dirty_state = 0u;
	ch->ce_sem_valid = false;
	ch->ce_dirty_bar = false;
	ch->ce_dirty_full = false;
	ch->ce_dirty_cnt = 0u;
	return need_rec;
}

bool mdev_drain_inflight_ce_pt(struct vgpu_rs_mdev *m, u32 *out_reconcile_claims)
{
	static u32 wait_to_log = 0;
	bool any_pending = false;
	u32 i, j, claims = 0u;

	for (i = 0; i < ARRAY_SIZE(m->chans); i++) {
		struct vgpu_guest_chan *ch = &m->chans[i];
		bool done = false;

		if (!ch->active || !ch->ce_dirty_state)
			continue;

		if (ch->shadow) {
			u32 tries;
			u64 cseq = 0;
			for (tries = 0; tries < 2500u; tries++) {
				cseq = vgpu_ce_shadow_read_completed_seq(ch->shadow);
				if (cseq >= ch->ce_dirty_seq) {
					(void)mdev_reap_shadow_chan_locked(m, ch);
					done = true;
					break;
				}
				if (tries < 250u)
					udelay(2);
				else
					usleep_range(50, 100);
			}
			if (!done && wait_to_log < 4u) {
				pr_info("vgpu_rs[vm%u]: ce_pt shadow wait timeout ho=0x%x cseq=%llu want=%llu\n",
					m->vm_id, ch->ho, cseq, ch->ce_dirty_seq);
				wait_to_log++;
			}
		} else if (ch->ce_sem_valid && ch->ce_sem_va) {
			static u32 sem_ok_log = 0;
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			u32 entries = ch->gp_entries ? ch->gp_entries : 1024u;
			bool gp_done = (uaddr == 0ULL);
			bool sem_done = false;
			u32 sv = 0, gp_get = 0, tries;
			u64 sem_pa = 0;
			bool sem_sys = false;
			/* Poll required semaphore strictly through its validated channel GMMU
			 * translation — never through fallback-capable mdev_ce_rw_va (Astra R3 #9). */
			bool sem_tr_ok = (mdev_chan_gmmu_walk(m, ch, ch->ce_sem_va, &sem_pa, &sem_sys) == 0);

			for (tries = 0; tries < 2500u && (!gp_done || !sem_done); tries++) {
				if (!gp_done) {
					if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, false))
						break;
					if (((gp_get + entries - ch->ce_dirty_put) % entries) < entries / 2u)
						gp_done = true;
				}
				if (!sem_done) {
					if (!sem_tr_ok ||
					    mdev_guest_mem_rw(m, sem_pa, sem_sys, &sv, 4, false))
						break;
					if ((s32)(sv - ch->ce_sem_val) >= 0)
						sem_done = true;
				}
				if (gp_done && sem_done) {
					done = true;
					break;
				}
				if (tries < 250u)
					udelay(2);
				else
					usleep_range(50, 100);
			}
			if (done && tries <= 2u)
				usleep_range(600, 900);
			if (done && sem_ok_log < 3u) {
				pr_info("vgpu_rs[vm%u]: ce_pt sem OK ho=0x%x tries=%u pages=%u\n",
					m->vm_id, ch->ho, tries, ch->ce_dirty_cnt);
				sem_ok_log++;
			}
			if (!done && wait_to_log < 4u) {
				pr_info("vgpu_rs[vm%u]: ce_pt sem wait timeout ho=0x%x va=0x%llx got=0x%x want=0x%x gp=%u/%u\n",
					m->vm_id, ch->ho, ch->ce_sem_va, sv, ch->ce_sem_val, gp_get, ch->ce_dirty_put);
				wait_to_log++;
			}
		} else {
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			if (uaddr) {
				u32 entries = ch->gp_entries ? ch->gp_entries : 1024u;
				u32 gp_get = 0, tries;
				for (tries = 0; tries < 2500u; tries++) {
					u32 ahead;
					if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, false))
						break;
					ahead = (gp_get + entries - ch->ce_dirty_put) % entries;
					if (ahead < entries / 2u) {
						done = true;
						break;
					}
					if (tries < 250u)
						udelay(2);
					else
						usleep_range(50, 100);
				}
				if (done)
					usleep_range(600, 900);
				else if (wait_to_log < 4u) {
					pr_info("vgpu_rs[vm%u]: ce_pt gp_get wait timeout ho=0x%x gp_get=%u want=%u\n",
						m->vm_id, ch->ho, gp_get, ch->ce_dirty_put);
					wait_to_log++;
				}
			}
		}

		bool keep_dirty = false;
		if (ch->ce_dirty_full) {
			mdev_mark_pt_full_resync(m);
		} else {
			for (j = 0; j < ch->ce_dirty_cnt; j++)
				mdev_mark_pt_page_dirty(m, ch->ce_dirty_pages[j]);
		}
		/* Retain completion evidence on timeout independently of whether the PT
		 * dirty list is non-empty (e.g. non-PT physical CE DMA, Astra R3 #9). */
		if (!done && ch->shadow) {
			/* Shadowed physical-CE channel: retain dirty state until trusted
			 * host comp_cpu reaches ce_dirty_seq (never poll guest memory). */
			keep_dirty = true;
		} else if (!done) {
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			u64 sem_pa = 0;
			bool sem_sys = false;
			bool sem_ok = false;

			if (ch->ce_sem_valid && ch->ce_sem_va &&
			    !mdev_chan_gmmu_walk(m, ch, ch->ce_sem_va, &sem_pa, &sem_sys))
				sem_ok = true;
			/* Never weaken a semaphore-required submission into a GP_GET-only
			 * queue entry when the semaphore VA fails translation (Astra R2 #9). */
			if (ch->ce_sem_valid && !sem_ok) {
				ch->ce_dirty_full = true;
				keep_dirty = true;
			} else {
				bool pushed = mdev_push_pending_fence(m, i, ch->submit.incarnation,
								      uaddr, ch->userd_is_sys, ch->gp_entries,
								      ch->ce_dirty_put, sem_ok, sem_pa, sem_sys,
								      ch->ce_sem_val, ch->ce_dirty_full,
								      ch->ce_dirty_pages, ch->ce_dirty_cnt,
								      ch->ce_dirty_overlay_seq,
								      ch->ce_dirty_unapplied_pt);
				if (!pushed) {
					/* Fence queue full even after retiring completed slots: keep channel
					 * dirty armed so the live submission is never forgotten (Astra #9). */
					ch->ce_dirty_full = true;
					keep_dirty = true;
				} else {
					/* Overlay & unapplied-PT ownership transferred to pending fence slot. */
					ch->ce_dirty_overlay_seq = 0ULL;
					ch->ce_dirty_unapplied_pt = false;
				}
			}
		}
		if (ch->ce_dirty_bar) {
			atomic_inc(&m->bar_tlb_gen);
			mdev_bar1_mark_dirty(m);
		}

		if (!keep_dirty) {
			if (done) {
				if (mdev_consume_completed_dirty_owner_locked(m, ch, false))
					claims++;
			} else {
				ch->ce_dirty_overlay_seq = 0ULL;
				ch->ce_dirty_unapplied_pt = false;
				ch->ce_dirty_state = 0u;
				ch->ce_sem_valid = false;
				ch->ce_dirty_bar = false;
				ch->ce_dirty_full = false;
				ch->ce_dirty_cnt = 0u;
			}
		}
		if (!done || keep_dirty)
			any_pending = true;
	}
	if (out_reconcile_claims)
		*out_reconcile_claims = claims;
	return any_pending;
}

bool mdev_retire_completed_fences_locked(struct vgpu_rs_mdev *m)
{
	u32 cap, fi, j;
	bool retired_any = false;

	lockdep_assert_held(&m->chan_lock);
	if (!m->fence_q || !vgpu_fence_queue_has_pending(m->fence_q))
		return false;
	cap = vgpu_fence_queue_capacity();
	for (fi = 0; fi < cap; fi++) {
		struct vgpu_pending_fence pf;
		u32 gp_get = 0, sv = 0, prog;
		bool gp_ok = false, sem_ok = false;

		if (vgpu_fence_queue_get(m->fence_q, fi, &pf) != 1)
			continue;
		/* Verify live channel incarnation before polling saved addresses (Astra #9). */
		if (pf.chan_idx >= ARRAY_SIZE(m->chans) ||
		    !m->chans[pf.chan_idx].active ||
		    m->chans[pf.chan_idx].submit.incarnation != pf.chan_incarnation) {
			mdev_detach_ce_pre_overlays_chan(m, pf.chan_idx, pf.chan_incarnation);
			if (fi < ARRAY_SIZE(m->fence_overlay_seq)) {
				m->fence_overlay_seq[fi] = 0ULL;
				m->fence_unapplied_pt[fi] = false;
			}
			mdev_mark_pt_full_resync(m);
			(void)vgpu_fence_queue_retire(m->fence_q, fi);
			retired_any = true;
			continue;
		}
		if (pf.uaddr != 0ULL)
			gp_ok = (mdev_guest_mem_rw(m, pf.uaddr + 0x88u,
						   pf.userd_is_sys != 0u,
						   &gp_get, 4, false) == 0);
		if (pf.sem_valid != 0u)
			sem_ok = (mdev_guest_mem_rw(m, pf.sem_pa,
						    pf.sem_is_sys != 0u,
						    &sv, 4, false) == 0);
		prog = vgpu_fence_eval_progress(pf.uaddr != 0ULL ? 1u : 0u,
						gp_ok ? 1u : 0u, gp_get,
						pf.put_target, pf.gp_entries,
						pf.sem_valid, sem_ok ? 1u : 0u,
						sv, pf.sem_val);
		if (pf.dirty_full != 0u) {
			if (prog == VGPU_FENCE_COMPLETED)
				mdev_mark_pt_full_resync(m);
		} else {
			for (j = 0; j < pf.dirty_cnt && j < VGPU_FENCE_MAX_DIRTY_PAGES; j++)
				mdev_mark_pt_page_dirty(m, pf.dirty_pages[j]);
		}
		if (prog == VGPU_FENCE_COMPLETED) {
			/* Route live-overlay & unapplied-PT retirement through unified helper so
			 * mirror_epoch advances and post-preliminary-sync doorbells must reconcile. */
			if (fi < ARRAY_SIZE(m->fence_overlay_seq) &&
			    (m->fence_overlay_seq[fi] || m->fence_unapplied_pt[fi])) {
				mdev_retire_overlay_locked(m, m->fence_overlay_seq[fi], false);
				m->fence_overlay_seq[fi] = 0ULL;
				m->fence_unapplied_pt[fi] = false;
			}
			(void)vgpu_fence_queue_retire(m->fence_q, fi);
			retired_any = true;
		}
	}
	return retired_any;
}

static int mdev_ce_rw_va(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
			 u64 va, void *buf, size_t len, bool write)
{
	u64 va_limit = mdev_is_v3(m) ? (1ULL << 57) : (1ULL << 49);
	u8 *p = buf;
	size_t done = 0;

	if (len > 0 && (va >= va_limit || (u64)len > va_limit - va))
		return -EINVAL;

	while (done < len) {
		u64 cur = va + done;
		u64 pa = 0;
		bool is_sys = false;
		size_t chunk = min_t(size_t, len - done, 0x1000u - (size_t)(cur & 0xfffu));
		int rc;

		/* Permit fallback ONLY on confirmed absent mapping (-ENOENT); propagate
		 * -EAGAIN, -EIO, or any table-read failure immediately (Astra R4/R8 #3). */
		int wrc = ch ? mdev_chan_gmmu_walk(m, ch, cur, &pa, &is_sys) : -ENOENT;
		if (wrc != 0 && wrc != -ENOENT)
			return wrc;
		if (wrc == 0) {
			rc = mdev_guest_mem_rw(m, pa, is_sys, p + done, chunk, write);
		} else {
			int brc = mdev_bar_gmmu_walk(m, true, cur, &pa, &is_sys);
			if (brc != 0 && brc != -ENOENT)
				return brc;
			if (brc == 0) {
				rc = mdev_guest_mem_rw(m, pa, is_sys, p + done, chunk, write);
			} else {
				rc = mdev_guest_mem_rw(m, cur, true, p + done, chunk, write);
				if (rc)
					rc = mdev_guest_mem_rw(m, cur, false, p + done, chunk, write);
			}
		}
		if (rc)
			return rc;
		done += chunk;
	}
	return 0;
}

struct vgpu_ce_staged_pb {
	struct list_head lnode;
	u64 pb_va;
	u32 dw;
	u32 *pb;
	u32 *orig_pb; /* original pushbuffer words for atomic rollback on partial writeback (Astra R3 #10) */
};

void mdev_free_staged_pres(struct list_head *pres)
{
	struct vgpu_ce_staged_pre *spre, *spre_tmp;

	list_for_each_entry_safe(spre, spre_tmp, pres, lnode) {
		list_del(&spre->lnode);
		kfree(spre->old_data);
		kfree(spre->data);
		kfree(spre);
	}
}

void mdev_detach_ce_pre_overlays(struct vgpu_rs_mdev *m, u64 owner_seq)
{
	struct vgpu_ce_staged_pre *spre, *spre_tmp;

	if (!owner_seq)
		return;
	mutex_lock(&m->pt_lock);
	list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
		if (spre->owner_seq == owner_seq) {
			u64 g_lo = (spre->h_pa >= m->slice.base) ? (spre->h_pa - m->slice.base) : 0ULL;
			u64 pg = g_lo & ~0xfffULL;
			u64 last_pg = (g_lo + (spre->len ? spre->len - 1ULL : 0ULL)) & ~0xfffULL;
			list_del(&spre->lnode);
			kfree(spre->old_data);
			kfree(spre->data);
			kfree(spre);
			while (pg <= last_pg) {
				mdev_mark_pt_page_dirty(m, pg);
				if (pg > last_pg - 0x1000ULL)
					break;
				pg += 0x1000ULL;
			}
		}
	}
	mutex_unlock(&m->pt_lock);
}

void mdev_detach_ce_pre_overlays_chan(struct vgpu_rs_mdev *m, u32 chan_idx,
					     u64 chan_incarnation)
{
	struct vgpu_ce_staged_pre *spre, *spre_tmp;

	mutex_lock(&m->pt_lock);
	list_for_each_entry_safe(spre, spre_tmp, &m->ce_pre_overlays, lnode) {
		if (spre->chan_idx == chan_idx && spre->chan_incarnation == chan_incarnation) {
			u64 g_lo = (spre->h_pa >= m->slice.base) ? (spre->h_pa - m->slice.base) : 0ULL;
			u64 pg = g_lo & ~0xfffULL;
			u64 last_pg = (g_lo + (spre->len ? spre->len - 1ULL : 0ULL)) & ~0xfffULL;
			list_del(&spre->lnode);
			kfree(spre->old_data);
			kfree(spre->data);
			kfree(spre);
			while (pg <= last_pg) {
				mdev_mark_pt_page_dirty(m, pg);
				if (pg > last_pg - 0x1000ULL)
					break;
				pg += 0x1000ULL;
			}
		}
	}
	mutex_unlock(&m->pt_lock);
}

static void mdev_chan_note_phys_sys_iova(struct vgpu_guest_chan *ch, u64 gpa)
{
	u64 pg_lo = gpa & ~0xfffULL;
	u64 pg_hi = pg_lo + 0x1000ULL;
	u32 k, j;

	if (!ch || pg_hi <= pg_lo || ch->phys_sys_overflow)
		return;
	/* Coalesce contiguous/overlapping pages and bridge adjacent intervals so
	 * large or out-of-order DMA buffers collapse cleanly (Astra R6/R7 #10). */
	for (k = 0; k < ch->phys_sys_cnt; k++) {
		if (pg_lo <= ch->phys_sys_ranges[k].hi && pg_hi >= ch->phys_sys_ranges[k].lo) {
			if (pg_lo < ch->phys_sys_ranges[k].lo)
				ch->phys_sys_ranges[k].lo = pg_lo;
			if (pg_hi > ch->phys_sys_ranges[k].hi)
				ch->phys_sys_ranges[k].hi = pg_hi;
			for (j = 0; j < ch->phys_sys_cnt; j++) {
				if (j == k)
					continue;
				if (ch->phys_sys_ranges[k].lo <= ch->phys_sys_ranges[j].hi &&
				    ch->phys_sys_ranges[k].hi >= ch->phys_sys_ranges[j].lo) {
					if (ch->phys_sys_ranges[j].lo < ch->phys_sys_ranges[k].lo)
						ch->phys_sys_ranges[k].lo = ch->phys_sys_ranges[j].lo;
					if (ch->phys_sys_ranges[j].hi > ch->phys_sys_ranges[k].hi)
						ch->phys_sys_ranges[k].hi = ch->phys_sys_ranges[j].hi;
					ch->phys_sys_ranges[j] = ch->phys_sys_ranges[ch->phys_sys_cnt - 1u];
					ch->phys_sys_cnt--;
					if (k == ch->phys_sys_cnt)
						k = j;
					break;
				}
			}
			return;
		}
	}
	if (ch->phys_sys_cnt < ARRAY_SIZE(ch->phys_sys_ranges)) {
		ch->phys_sys_ranges[ch->phys_sys_cnt].lo = pg_lo;
		ch->phys_sys_ranges[ch->phys_sys_cnt].hi = pg_hi;
		ch->phys_sys_cnt++;
	} else {
		ch->phys_sys_overflow = true;
	}
}

/* Record an in-flight RPC_FN_GSP_RM_ALLOC pinned range atomically under pin_lock
 * so vgpu_vfio_dma_unmap can never release its backing before channel publication
 * (Astra R7 #10). */
void mdev_rpc_note_alloc_sys_range_locked(struct vgpu_rs_mdev *m, u64 gpa, u64 len)
{
	u64 lo = gpa & ~0xfffULL;
	u64 hi;
	u32 k;

	lockdep_assert_held(&m->pin_lock);
	if (!m || !m->rpc_alloc_inflight || !len)
		return;
	if (gpa + len < gpa) {
		m->rpc_alloc_pin_ovf = true;
		m->rpc_alloc_min_gpa = 0ULL;
		m->rpc_alloc_max_gpa = U64_MAX;
		return;
	}
	hi = PAGE_ALIGN(gpa + len);
	if (hi <= lo) {
		m->rpc_alloc_pin_ovf = true;
		m->rpc_alloc_min_gpa = 0ULL;
		m->rpc_alloc_max_gpa = U64_MAX;
		return;
	}
	if (lo < m->rpc_alloc_min_gpa)
		m->rpc_alloc_min_gpa = lo;
	if (hi > m->rpc_alloc_max_gpa)
		m->rpc_alloc_max_gpa = hi;
	if (m->rpc_alloc_pin_ovf)
		return;
	for (k = 0; k < m->rpc_alloc_pin_cnt; k++) {
		if (lo <= m->rpc_alloc_pin_hi[k] && hi >= m->rpc_alloc_pin_lo[k]) {
			if (lo < m->rpc_alloc_pin_lo[k])
				m->rpc_alloc_pin_lo[k] = lo;
			if (hi > m->rpc_alloc_pin_hi[k])
				m->rpc_alloc_pin_hi[k] = hi;
			return;
		}
	}
	if (m->rpc_alloc_pin_cnt < ARRAY_SIZE(m->rpc_alloc_pin_lo)) {
		m->rpc_alloc_pin_lo[m->rpc_alloc_pin_cnt] = lo;
		m->rpc_alloc_pin_hi[m->rpc_alloc_pin_cnt] = hi;
		m->rpc_alloc_pin_cnt++;
	} else {
		m->rpc_alloc_pin_ovf = true;
	}
}

/* Interval overlap helper that properly supports page base 0 (Astra R6 #10). */
bool mdev_interval_overlaps(u64 lo, u64 hi, u64 u_lo, u64 u_hi)
{
	if (hi <= lo || u_hi <= u_lo)
		return false;
	return (lo < u_hi && hi > u_lo);
}

bool mdev_rpc_alloc_overlaps_locked(const struct vgpu_rs_mdev *m, u64 u_lo, u64 u_hi)
{
	u32 k;

	if (!m || !m->rpc_alloc_inflight)
		return false;
	if (m->rpc_alloc_pin_ovf)
		return true;
	for (k = 0; k < m->rpc_alloc_pin_cnt; k++) {
		if (mdev_interval_overlaps(m->rpc_alloc_pin_lo[k],
					   m->rpc_alloc_pin_hi[k], u_lo, u_hi))
			return true;
	}
	return false;
}

bool mdev_page_range_overlaps(u64 base, u64 len, u64 u_lo, u64 u_hi)
{
	u64 p_lo = base & ~0xfffULL;
	u64 p_hi;

	if (!len || base + len < base)
		return false;
	p_hi = PAGE_ALIGN(base + len);
	return mdev_interval_overlaps(p_lo, p_hi, u_lo, u_hi);
}

/* Return true iff `ch` has any tracked physical-SYS DMA pin or multi-page sysmem
 * channel descriptor overlapping `[u_lo .. u_hi)` (which already expands across
 * every coalesced 2 MiB run being released, Astra R6 #10). */
bool mdev_chan_overlaps_unmap(const struct vgpu_guest_chan *ch, u64 u_lo, u64 u_hi)
{
	u32 k;

	if (!ch || !ch->active)
		return false;
	if (ch->phys_sys_overflow || ch->ctrl_sys_overflow)
		return true;
	for (k = 0; k < ch->phys_sys_cnt; k++) {
		if (mdev_interval_overlaps(ch->phys_sys_ranges[k].lo,
					   ch->phys_sys_ranges[k].hi, u_lo, u_hi))
			return true;
	}
	for (k = 0; k < ch->ctrl_sys_cnt; k++) {
		if (mdev_interval_overlaps(ch->ctrl_sys_ranges[k].lo,
					   ch->ctrl_sys_ranges[k].hi, u_lo, u_hi))
			return true;
	}
	if (ch->inst_is_sys && !ch->is_shadowed && !ch->hw_inst_dma &&
	    mdev_page_range_overlaps(ch->inst_base, 0x1000ULL, u_lo, u_hi))
		return true;
	if (ch->userd_is_sys && !ch->is_shadowed) {
		if (mdev_page_range_overlaps(ch->userd_base, 0x1000ULL, u_lo, u_hi))
			return true;
		if (ch->userd_alt && mdev_page_range_overlaps(ch->userd_alt, 0x1000ULL, u_lo, u_hi))
			return true;
	}
	if (ch->errn_is_sys && mdev_page_range_overlaps(ch->errn_base, 0x1000ULL, u_lo, u_hi))
		return true;
	return false;
}

struct vgpu_ce_scan_cb_ctx {
	struct vgpu_rs_mdev *m;
	struct vgpu_guest_chan *ch;
	struct list_head *staged_pres;
};

static int32_t mdev_ce_pin_gpa_cb(void *vctx, uint64_t gpa, uint64_t *out_hdma)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u64 hdma = 0;

	if (mdev_pin_gpa(c->m, gpa, &hdma))
		return -EIO;
	mdev_chan_note_phys_sys_iova(c->ch, gpa);
	*out_hdma = hdma;
	return 0;
}

static uint32_t mdev_ce_wait_acq_cb(void *vctx, uint64_t sva, uint32_t want)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u32 cur_sv = 0;

	if (!sva)
		return 0u;
	/* One check, no wait: chan_lock is held here. The GPU waits for the ACQUIRE
	 * itself; only a batch with page-table writes or missed VAs has to see it
	 * satisfied first, and the doorbell path polls for those after it drops the lock. */
	if (!mdev_ce_rw_va(c->m, c->ch, sva, &cur_sv, 4, false) &&
	    (s32)(cur_sv - want) >= 0)
		return 1u;
	return 0u;
}

static int32_t mdev_ce_walk_va_cb(void *vctx, uint64_t va, uint64_t *out_pa, uint32_t *out_is_sys)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u64 pa = 0;
	bool is_sys = false;
	int wrc;

	/* Preserve exact walk status (-ENOENT absent vs -EAGAIN/-EIO error, Astra R5 #3). */
	wrc = mdev_chan_gmmu_walk(c->m, c->ch, va, &pa, &is_sys);
	if (wrc != 0)
		return wrc;
	*out_pa = pa;
	*out_is_sys = is_sys ? 1u : 0u;
	return 0;
}

static uint32_t mdev_ce_test_bloom_cb(void *vctx, uint64_t gpa)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	unsigned long bit = vgpu_pt_map_bit(gpa);
	u32 flags = 0u;

	if (test_bit(bit, c->m->pt_page_bloom))
		flags |= VGPU_CE_BLOOM_PT;
	if (test_bit(bit, c->m->bar_pt_bloom) || test_bit(bit, c->m->bar1_pt_bloom))
		flags |= VGPU_CE_BLOOM_BAR;
	return flags;
}

static uint32_t mdev_ce_vram_zero_cb(void *vctx, uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	u8 *cur_v;
	bool zero;

	if (!len || len > 4096u)
		return 0u;
	cur_v = kmalloc(len, GFP_KERNEL);
	if (!cur_v)
		return 0u;
	vgpu_rs_phys_vram_rw(c->m->parent, h_pa, cur_v, len, false);
	zero = !memchr_inv(cur_v, 0, len);
	kfree(cur_v);
	return zero ? 1u : 0u;
}

/* Snapshot current VRAM and check strictly monotonic pre-copy safety (Astra R2 #8):
 * rejects ALL 0x8 sparse entries, ALL non-zero unmaps, AND ALL valid-over-different-valid
 * replacements. Returns the allocated old VRAM snapshot in *out_old_buf so commit writes
 * ONLY newly installed valid 8-byte words (skipping 0x0 halves & unchanged words). */
static bool mdev_ce_precopy_buf_valid(struct vgpu_rs_mdev *m, u64 h_pa,
				      const u8 *data, size_t len, u8 **out_old_buf)
{
	u8 *old_buf;
	bool ok;

	*out_old_buf = NULL;
	if ((h_pa & 7ULL) != 0ULL || len < 8u || (len & 7u) != 0u || len > 16384u)
		return false;
	old_buf = kmalloc(len, GFP_KERNEL);
	if (!old_buf)
		return false;
	if (vgpu_rs_phys_vram_rw(m->parent, h_pa, old_buf, len, false) != 0) {
		kfree(old_buf);
		return false;
	}
	ok = vgpu_ce_precopy_monotonic_valid_v1(old_buf, data, len) != 0u;
	if (!ok) {
		kfree(old_buf);
		return false;
	}
	*out_old_buf = old_buf;
	return true;
}

static uint32_t mdev_ce_stage_sys_cb(void *vctx, uint64_t g_src_pa, uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	struct vgpu_ce_staged_pre *spre = kmalloc(sizeof(*spre), GFP_KERNEL);

	if (!spre)
		return 0u;
	spre->data = kmalloc(len, GFP_KERNEL);
	spre->old_data = NULL;
	if (spre->data &&
	    !vfio_dma_rw(&c->m->vdev, g_src_pa, spre->data, len, false) &&
	    mdev_ce_precopy_buf_valid(c->m, h_pa, spre->data, len, &spre->old_data)) {
		spre->h_pa = h_pa;
		spre->len = len;
		list_add_tail(&spre->lnode, c->staged_pres);
		return 1u;
	}
	kfree(spre->old_data);
	kfree(spre->data);
	kfree(spre);
	return 0u;
}

static uint32_t mdev_ce_stage_va_cb(void *vctx, uint64_t src_va, uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	struct vgpu_ce_staged_pre *spre = kmalloc(sizeof(*spre), GFP_KERNEL);

	if (!spre)
		return 0u;
	spre->data = kmalloc(len, GFP_KERNEL);
	spre->old_data = NULL;
	if (spre->data &&
	    !mdev_ce_rw_va(c->m, c->ch, src_va, spre->data, len, false) &&
	    mdev_ce_precopy_buf_valid(c->m, h_pa, spre->data, len, &spre->old_data)) {
		spre->h_pa = h_pa;
		spre->len = len;
		list_add_tail(&spre->lnode, c->staged_pres);
		return 1u;
	}
	kfree(spre->old_data);
	kfree(spre->data);
	kfree(spre);
	return 0u;
}

static uint32_t mdev_ce_stage_fill_cb(void *vctx, uint8_t kind, uint32_t ca, uint32_t cb,
				      uint64_t h_pa, size_t len)
{
	struct vgpu_ce_scan_cb_ctx *c = vctx;
	struct vgpu_ce_staged_pre *spre = kmalloc(sizeof(*spre), GFP_KERNEL);
	size_t off;

	if (!spre)
		return 0u;
	spre->data = kmalloc(len, GFP_KERNEL);
	spre->old_data = NULL;
	if (!spre->data) {
		kfree(spre);
		return 0u;
	}
	if (kind == 1u) {
		for (off = 0; off + 4u <= len; off += 4u)
			put_unaligned_le32(ca, spre->data + off);
	} else {
		for (off = 0; off + 8u <= len; off += 8u) {
			put_unaligned_le32(ca, spre->data + off);
			put_unaligned_le32(cb, spre->data + off + 4u);
		}
	}
	if (!mdev_ce_precopy_buf_valid(c->m, h_pa, spre->data, len, &spre->old_data)) {
		kfree(spre->data);
		kfree(spre);
		return 0u;
	}
	spre->h_pa = h_pa;
	spre->len = len;
	list_add_tail(&spre->lnode, c->staged_pres);
	return 1u;
}

static void mdev_ce_guard_fail_chan(struct vgpu_rs_mdev *m,
				    struct vgpu_guest_chan *ch)
{
	u8 rc_hdr[14];
	__le16 rc_status = cpu_to_le16(0xffffu);

	if (ch->ce_guard_rejected)
		return;
	ch->ce_guard_rejected = true;
	if (ch->errn_base) {
		memset(rc_hdr, 0, sizeof(rc_hdr));
		put_unaligned_le32(0x1fu, rc_hdr + 8);
		if (mdev_guest_mem_rw(m, ch->errn_base, ch->errn_is_sys,
				      rc_hdr, sizeof(rc_hdr), true) == 0) {
			wmb();
			(void)mdev_guest_mem_rw(m, ch->errn_base + 14ULL,
						ch->errn_is_sys, &rc_status,
						sizeof(rc_status), true);
		}
	}
	/* Deactivate (not permanently quarantine) the channel submit state so future
	 * doorbells on this failed channel are blocked while the slot stays reusable
	 * once the guest frees it. */
	(void)vgpu_chan_submit_deactivate(&ch->submit);
	if (m->bar0_model) {
		unsigned long bflags;
		u32 l0 = 0u, l1 = 0u;
		int inj;
		spin_lock_irqsave(&m->bar0_lock, bflags);
		/* Route through the guest's enabled non-stall engine vectors (LEAF[0] on
		 * Ampere, LEAF[0..1] on Blackwell) so MSI-X wakeup reaches the guest ISR. */
		(void)vgpu_guest_bar0_read32(m->bar0_model, 0x00b81200u, 0ULL, &l0);
		(void)vgpu_guest_bar0_read32(m->bar0_model, 0x00b81204u, 0ULL, &l1);
		if (l0 == 0u && l1 == 0u) {
			l0 = 0x000000ffu;
			l1 = 0x1u;
		}
		inj = vgpu_guest_bar0_raise_nonstall(m->bar0_model, l0, l1);
		spin_unlock_irqrestore(&m->bar0_lock, bflags);
		if (inj == 1)
			mdev_inject_irq(m, 0);
	}
}

void mdev_free_staged_pbs(struct list_head *pbs)
{
	struct vgpu_ce_staged_pb *spb, *spb_tmp;
	list_for_each_entry_safe(spb, spb_tmp, pbs, lnode) {
		list_del(&spb->lnode);
		kvfree(spb->orig_pb);
		kvfree(spb->pb);
		kfree(spb);
	}
}

/* Commit staged pushbuffer writebacks atomically; if any pushbuffer write
 * fails (including mid-page-loop partial writeback), roll back BOTH the failing
 * pushbuffer and every earlier pushbuffer from orig_pb. If any restore fails,
 * quarantine the channel and VM so a torn relocated prefix can never be scanned
 * or executed (Astra R3 #10 & R4 #10). */
bool mdev_commit_staged_pbs(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				   struct list_head *pbs)
{
	struct vgpu_ce_staged_pb *spb, *rb;
	bool ok = true;

	list_for_each_entry(spb, pbs, lnode) {
		if (mdev_ce_rw_va(m, ch, spb->pb_va, spb->pb, (size_t)spb->dw * 4u, true)) {
			bool restore_ok = true;

			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: pb writeback va=0x%llx dw=%u\n",
					    m->vm_id, spb->pb_va, spb->dw);
			ok = false;
			/* Restore failing pushbuffer itself (may have written earlier pages)
			 * and every earlier pushbuffer in reverse order. */
			rb = spb;
			list_for_each_entry_from_reverse(rb, pbs, lnode) {
				if (!rb->orig_pb ||
				    mdev_ce_rw_va(m, ch, rb->pb_va, rb->orig_pb,
						  (size_t)rb->dw * 4u, true) != 0)
					restore_ok = false;
			}
			wmb();
			if (!restore_ok) {
				pr_err("vgpu_rs[vm%u]: CE pb writeback rollback FAILED on ho=0x%x — quarantining channel & VM\n",
				       m->vm_id, ch->ho);
				(void)vgpu_chan_submit_quarantine(&ch->submit);
				m->teardown_quarantined = true;
			}
			break;
		}
	}
	if (ok && !list_empty(pbs))
		wmb();
	mdev_free_staged_pbs(pbs);
	return ok;
}

/* Translate and validate physical-addressing Copy Engine methods (and NVC56F
 * TLB_INVALIDATE) inside a channel's new GPFIFO pushbuffers before ringing the
 * real GPU doorbell via Verus-verified Rust (`vgpu_ce_scan_pb_v1`). Fail-closed
 * & atomic: stages all PB writebacks and pre-apply VRAM copies until the ENTIRE
 * GPFIFO batch passes. */
/* Shared sticky CE register loader used by BOTH legacy and shadowed CE
 * submission paths so `addr_domain_flags` and all sticky state are always
 * restored identically across doorbell boundaries (Astra PR #4 Round-4 #2). */
void mdev_ce_load_init_regs(const struct vgpu_guest_chan *ch,
			    struct vgpu_ce_chan_regs *init_regs,
			    bool carry_skip)
{
	memset(init_regs, 0, sizeof(*init_regs));
	init_regs->carry_non_ce_skip = carry_skip ? ch->carry_non_ce_skip : 0u;
	init_regs->subch_mask = ch->ce_subch_mask;
	init_regs->addr_domain_flags = ch->ce_addr_domain_flags;
	init_regs->src_pm = ch->ce_src_pm;
	init_regs->dst_pm = ch->ce_dst_pm;
	init_regs->in_hi = ch->ce_in_hi;
	init_regs->in_lo = ch->ce_in_lo;
	init_regs->out_hi = ch->ce_out_hi;
	init_regs->out_lo = ch->ce_out_lo;
	init_regs->pitch_in = ch->ce_pitch_in;
	init_regs->pitch_out = ch->ce_pitch_out;
	init_regs->line_len = ch->ce_line_len;
	init_regs->line_cnt = ch->ce_line_cnt ? ch->ce_line_cnt : 1u;
	init_regs->remap_ca = ch->ce_remap_ca;
	init_regs->remap_cb = ch->ce_remap_cb;
	init_regs->remap_comp = ch->ce_remap_comp;
	init_regs->ce_sem_hi = ch->ce_sem_hi;
	init_regs->ce_sem_lo = ch->ce_sem_lo;
	init_regs->ce_sem_pay = ch->ce_sem_pay;
	init_regs->host_sem_hi = ch->host_sem_hi;
	init_regs->host_sem_lo = ch->host_sem_lo;
	init_regs->host_sem_pay = ch->host_sem_pay;
	init_regs->host_sem_pay_hi = ch->host_sem_pay_hi;
	init_regs->host_sem_hi2 = ch->host_sem_hi2;
	init_regs->host_sem_lo2 = ch->host_sem_lo2;
	init_regs->host_sem_pay2 = ch->host_sem_pay2;
	init_regs->dst_blk_size = ch->ce_dst_blk_size;
	init_regs->dst_width = ch->ce_dst_width;
	init_regs->dst_height = ch->ce_dst_height;
	init_regs->dst_depth = ch->ce_dst_depth;
	init_regs->dst_layer = ch->ce_dst_layer;
	init_regs->dst_origin = ch->ce_dst_origin;
	init_regs->src_blk_size = ch->ce_src_blk_size;
	init_regs->src_width = ch->ce_src_width;
	init_regs->src_height = ch->ce_src_height;
	init_regs->src_depth = ch->ce_src_depth;
	init_regs->src_layer = ch->ce_src_layer;
	init_regs->src_origin = ch->ce_src_origin;
}

void mdev_ce_restore_regs(struct vgpu_guest_chan *ch,
			  const struct vgpu_ce_chan_regs *regs)
{
	ch->carry_non_ce_skip = regs->carry_non_ce_skip;
	ch->ce_subch_mask = regs->subch_mask;
	ch->ce_addr_domain_flags = regs->addr_domain_flags;
	ch->ce_src_pm = regs->src_pm;
	ch->ce_dst_pm = regs->dst_pm;
	ch->ce_in_hi = regs->in_hi;
	ch->ce_in_lo = regs->in_lo;
	ch->ce_out_hi = regs->out_hi;
	ch->ce_out_lo = regs->out_lo;
	ch->ce_pitch_in = regs->pitch_in;
	ch->ce_pitch_out = regs->pitch_out;
	ch->ce_line_len = regs->line_len;
	ch->ce_line_cnt = regs->line_cnt;
	ch->ce_remap_ca = regs->remap_ca;
	ch->ce_remap_cb = regs->remap_cb;
	ch->ce_remap_comp = regs->remap_comp;
	ch->ce_sem_hi = regs->ce_sem_hi;
	ch->ce_sem_lo = regs->ce_sem_lo;
	ch->ce_sem_pay = regs->ce_sem_pay;
	ch->host_sem_hi = regs->host_sem_hi;
	ch->host_sem_lo = regs->host_sem_lo;
	ch->host_sem_pay = regs->host_sem_pay;
	ch->host_sem_pay_hi = regs->host_sem_pay_hi;
	ch->host_sem_hi2 = regs->host_sem_hi2;
	ch->host_sem_lo2 = regs->host_sem_lo2;
	ch->host_sem_pay2 = regs->host_sem_pay2;
	ch->ce_dst_blk_size = regs->dst_blk_size;
	ch->ce_dst_width = regs->dst_width;
	ch->ce_dst_height = regs->dst_height;
	ch->ce_dst_depth = regs->dst_depth;
	ch->ce_dst_layer = regs->dst_layer;
	ch->ce_dst_origin = regs->dst_origin;
	ch->ce_src_blk_size = regs->src_blk_size;
	ch->ce_src_width = regs->src_width;
	ch->ce_src_height = regs->src_height;
	ch->ce_src_depth = regs->src_depth;
	ch->ce_src_layer = regs->src_layer;
	ch->ce_src_origin = regs->src_origin;
}

/* Scans of one doorbell while the ring keeps changing. */
#define VGPU_CE_RING_RESCANS 16u

/* Are the `n` entries from `start` still what the scan read? */
static bool mdev_ce_ring_unchanged(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				   const u32 *seen, u32 start, u32 n, u32 entries)
{
	u32 done = 0u;

	while (done < n) {
		u32 pos = (start + done) % entries;
		u32 cnt = min3(n - done, entries - pos, VGPU_CE_GPE_CHUNK);

		if (mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)pos * 8ULL,
				  m->ce_gpe_buf, (size_t)cnt * 8u, false))
			return true; /* the scan reports read errors */
		if (memcmp(m->ce_gpe_buf, seen + done * 2u, (size_t)cnt * 8u))
			return false;
		done += cnt;
	}
	return true;
}

/* Windows may ring a doorbell while entries below GP_PUT still hold zeros or a submission
 * of the last lap. Those parse, so the scan passes, and Windows writes the real entries
 * after it. The parser state is then that of the old ones, and the next pushbuffer may
 * start in the middle of a method for the scanner. So keep each batch until the GPU has
 * fetched it, and scan again from the first one that is not what the scan read. */
void mdev_ce_journal_keep(struct vgpu_gpfifo_journal *j, u32 cnt)
{
	while (j && j->cnt > cnt) {
		kvfree(j->b[--j->cnt].e);
		j->b[j->cnt].e = NULL;
	}
}

static void mdev_ce_journal_drop_oldest(struct vgpu_gpfifo_journal *j)
{
	kvfree(j->b[0].e);
	j->cnt--;
	memmove(&j->b[0], &j->b[1], j->cnt * sizeof(j->b[0]));
	j->b[j->cnt].e = NULL;
}

/* The batch to scan again from, or NULL. `gp_get` was read before this. Forgets the
 * batches that the GPU has fetched. A pushbuffer that the GPU has passed may already hold
 * the next submission, so what changed is read again only from `gp_get` on. For the part
 * before it only the parser position is unknown, and a submission that the GPU ran to
 * its end leaves no method open: the skip count starts at zero again. */
static noinline_for_stack struct vgpu_gpfifo_batch *
mdev_ce_journal_check(struct vgpu_rs_mdev *m,
						       struct vgpu_guest_chan *ch,
						       u32 gp_put, u32 gp_get, u32 entries)
{
	struct vgpu_gpfifo_journal *j = ch->jr;
	u32 i;

	if (!j || !j->cnt)
		return NULL;
	i = j->cnt - 1u;
	if (ch->is_phys_ce || (j->b[i].start + j->b[i].n) % entries != ch->last_gp_put) {
		mdev_ce_journal_keep(j, 0u);
		return NULL;
	}
	/* The new entries may have overwritten batches of the last lap. */
	while (j->cnt && (ch->last_gp_put + entries - j->b[0].start) % entries +
			 (gp_put + entries - ch->last_gp_put) % entries >= entries)
		mdev_ce_journal_drop_oldest(j);
	while (j->cnt) {
		struct vgpu_gpfifo_batch *b = &j->b[0];
		u32 got = gp_get < entries ? (gp_get + entries - b->start) % entries : 0u;
		bool same = mdev_ce_ring_unchanged(m, ch, b->e, b->start, b->n, entries);

		if (got > (gp_put + entries - b->start) % entries)
			got = 0u; /* before this batch */
		if (got >= b->n) {
			mdev_ce_journal_drop_oldest(j);
			if (same)
				continue;
			if (!j->cnt) {
				ch->carry_non_ce_skip = 0u;
			} else if (j->b[0].regs.carry_non_ce_skip) {
				j->b[0].regs.carry_non_ce_skip = 0u;
				return &j->b[0];
			}
			continue;
		}
		if (!same) {
			if (got) {
				memmove(b->e, b->e + got * 2u, (size_t)(b->n - got) * 8u);
				b->start = gp_get;
				b->n -= got;
				b->regs.carry_non_ce_skip = 0u;
			}
			return b;
		}
		break;
	}
	for (i = 1; i < j->cnt; i++)
		if (!mdev_ce_ring_unchanged(m, ch, j->b[i].e, j->b[i].start, j->b[i].n, entries))
			return &j->b[i];
	return NULL;
}

/* Keep `e`, which this takes over, as the batch from `start` to the new last_gp_put. */
static noinline_for_stack void mdev_ce_journal_add(struct vgpu_guest_chan *ch, u32 *e, u32 start, u32 n,
				u64 pb_ext_base, const struct vgpu_ce_chan_regs *regs)
{
	struct vgpu_gpfifo_journal *j = ch->jr;
	struct vgpu_gpfifo_batch *b;

	if (!j && !ch->is_phys_ce)
		j = ch->jr = kvzalloc(sizeof(*j), GFP_KERNEL);
	if (!j || ch->is_phys_ce || !n) {
		kvfree(e);
		return;
	}
	if (j->cnt == VGPU_GPJ_BATCHES)
		mdev_ce_journal_drop_oldest(j);
	b = &j->b[j->cnt++];
	b->e = e;
	b->start = start;
	b->n = n;
	b->pb_ext_base = pb_ext_base;
	b->regs = *regs;
}

bool mdev_translate_ce_gpfifo(struct vgpu_rs_mdev *m, struct vgpu_guest_chan *ch,
				     bool *out_touched_pt, bool *out_did_phys,
				     bool *out_pre_copied, bool *out_unapplied_pt,
				     struct vgpu_ce_retry_sem *retry_sem,
				     struct list_head *out_staged_pbs,
				     struct list_head *out_staged_pres)
{
	u32 gp_put = 0, entries, cur, steps = 0, inst_cnt;
	struct vgpu_ce_chan_regs init_regs;
	struct vgpu_ce_batch_summary sum;
	struct vgpu_ce_scan_cb_ctx cb_ctx;
	struct vgpu_ce_scan_ops scan_ops;
	LIST_HEAD(staged_pbs);
	LIST_HEAD(staged_pres);
	struct vgpu_ce_staged_pb *spb;
	bool ok_all = true;
	u32 *seen = NULL, n_new = 0u, n_seen, rescans = 0u, start, gp_get = ~0u;
	struct vgpu_gpfifo_batch *again;
	bool drop_carry = false;

	if (out_touched_pt)
		*out_touched_pt = false;
	if (out_did_phys)
		*out_did_phys = false;
	if (out_pre_copied)
		*out_pre_copied = false;
	if (out_unapplied_pt)
		*out_unapplied_pt = false;
	if (!ch || !ch->active || !ch->gp_offset)
		return true;
	if (!m->ce_batch_state || !mdev_slice_lease_valid(m))
		return false;

	{
		u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
		if (mdev_guest_mem_rw(m, uaddr + 0x8cu, ch->userd_is_sys, &gp_put, 4, false)) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: userd read uaddr=0x%llx\n", m->vm_id, uaddr);
			return false;
		}
		if (ch->is_phys_ce && gp_put == ch->last_gp_put &&
		    ch->userd_alt && !ch->userd_active) {
			u32 alt_put = 0;
			if (!mdev_guest_mem_rw(m, ch->userd_alt + 0x8cu, ch->userd_is_sys, &alt_put, 4, false) &&
			    alt_put != ch->last_gp_put) {
				gp_put = alt_put;
				ch->userd_active = ch->userd_alt;
			}
		}
	}
	entries = ch->gp_entries ? ch->gp_entries : 1024u;
	if (gp_put >= entries) {
		pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: gp_put=%u >= entries=%u\n", m->vm_id, gp_put, entries);
		return false;
	}

	if (gp_put != ch->last_gp_put || (ch->jr && ch->jr->cnt)) {
		u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;

		if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, false))
			gp_get = ~0u;
	}
	/* Windows takes back entries that the GPU has not fetched by lowering
	 * GP_PUT. Nothing is new then; a scan would run once around the ring. */
	if (gp_put != ch->last_gp_put && gp_get < entries &&
	    (gp_put + entries - gp_get) % entries <
	    (ch->last_gp_put + entries - gp_get) % entries &&
	    (gp_put + entries - ch->last_gp_put) % entries > entries / 2u) {
		struct vgpu_gpfifo_journal *j = ch->jr;
		u32 i = j ? j->cnt : 0u;

		if (i && !ch->is_phys_ce &&
		    (j->b[i - 1u].start + j->b[i - 1u].n) % entries == ch->last_gp_put)
			while (i && (gp_put + entries - j->b[i - 1u].start) % entries >= j->b[i - 1u].n)
				i--;
		else
			i = 0u;
		if (i) { /* Within a batch: the parser state goes back too. */
			ch->last_gp_put = j->b[i - 1u].start;
			ch->gp_pb_ext_base = j->b[i - 1u].pb_ext_base;
			mdev_ce_restore_regs(ch, &j->b[i - 1u].regs);
			mdev_ce_journal_keep(j, i - 1u);
		} else {
			mdev_ce_journal_keep(j, 0u);
			ch->last_gp_put = gp_put;
		}
		if (ch->last_gp_put == gp_put)
			return true;
	}

	/* Windows rings the doorbell for a run of padding entries and lets the entries behind
	 * them be filled in while the GPU works through the padding. Until then they hold
	 * zeros or a submission of the last lap, whose pushbuffers may be reused. So keep
	 * what was read, and scan again if the ring is different afterwards. */
	start = ch->last_gp_put;
	n_new = (gp_put + entries - start) % entries;
	again = mdev_ce_journal_check(m, ch, gp_put, gp_get, entries);
	if (again) {
		start = again->start;
		n_new = (gp_put + entries - start) % entries;
		pr_info_ratelimited("vgpu_rs[vm%u]: tok=0x%x entries were filled in after their scan, %u scanned again\n",
				    m->vm_id, ch->work_token, n_new);
	}
	if (n_new) {
		seen = kvmalloc_array(n_new, 2u * sizeof(u32), GFP_KERNEL);
		if (!seen)
			return false;
	}
rescan:
	n_seen = 0u;
	m->ce_pb_scan++;
	if (again)
		init_regs = again->regs;
	else
		mdev_ce_load_init_regs(ch, &init_regs, !drop_carry);

	inst_cnt = mdev_snapshot_inst_bases(m, m->ce_inst_snap, ARRAY_SIZE(m->ce_inst_snap));
	if (vgpu_ce_batch_init_v1(m->ce_batch_state, &init_regs,
				  ch->is_ce_chan ? 1u : 0u,
				  (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) ? 1u : 0u,
				  m->slice.base, m->slice.size,
				  m->ce_inst_snap, inst_cnt) != VGPU_OK)
		goto err_seen;
	if (m->parent && m->parent->chip_detected &&
	    vgpu_ce_batch_set_profile_v1(m->ce_batch_state, m->parent->chip.profile_id) != VGPU_OK)
		goto err_seen;

	cb_ctx.m = m;
	cb_ctx.ch = ch;
	cb_ctx.staged_pres = &staged_pres;
	scan_ops.ctx = &cb_ctx;
	scan_ops.pin_gpa = mdev_ce_pin_gpa_cb;
	scan_ops.wait_acquire_sem = mdev_ce_wait_acq_cb;
	scan_ops.walk_chan_va = mdev_ce_walk_va_cb;
	scan_ops.test_bloom = mdev_ce_test_bloom_cb;
	scan_ops.is_host_vram_zero = mdev_ce_vram_zero_cb;
	scan_ops.stage_precopy_sys = mdev_ce_stage_sys_cb;
	scan_ops.stage_precopy_va = mdev_ce_stage_va_cb;
	scan_ops.stage_precopy_fill = mdev_ce_stage_fill_cb;

	lockdep_assert_held(&m->chan_lock);
	cur = start;
	{
		u64 init_pb_ext_base = again ? again->pb_ext_base : ch->gp_pb_ext_base;
		u64 batch_pb_ext_base = init_pb_ext_base;
		u32 gpe_pos = 0u, gpe_cnt = 0u;

	while (cur != gp_put && steps < entries && ok_all) {
		u32 gpe[2] = { 0, 0 };
		u64 pb_va;
		u32 dw;

		/* Windows pads its GPFIFO with hundreds of entries per doorbell, so
		 * read the published entries in chunks (never across the ring end). */
		if (gpe_pos == gpe_cnt) {
			u32 avail = (gp_put > cur) ? (gp_put - cur) : (entries - cur);

			gpe_cnt = min_t(u32, avail, VGPU_CE_GPE_CHUNK);
			gpe_pos = 0u;
			if (mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)cur * 8ULL,
					  m->ce_gpe_buf, (size_t)gpe_cnt * 8u, false)) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: gpe read va=0x%llx cur=%u\n",
						    m->vm_id, ch->gp_offset + (u64)cur * 8ULL, cur);
				ok_all = false;
				break;
			}
		}
		gpe[0] = m->ce_gpe_buf[gpe_pos * 2u];
		gpe[1] = m->ce_gpe_buf[gpe_pos * 2u + 1u];
		gpe_pos++;
		if (n_seen < n_new) {
			seen[n_seen * 2u] = gpe[0];
			seen[n_seen * 2u + 1u] = gpe[1];
			n_seen++;
		}
		if (vgpu_ce_batch_carry_skip_v1(m->ce_batch_state) > 0u && (gpe[0] & 3u) != 0u) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: conditional GPE with carry_skip\n", m->vm_id);
			ok_all = false;
			break;
		}
		dw = (gpe[1] >> 10) & 0x1fffffu;
		if (dw == 0u && mdev_is_v3(m) &&
		    (gpe[1] & 0x7fffffffu) == 0x04u &&
		    (gpe[0] & ~0x01ffff00u) == 0u) {
			/* Hopper/Blackwell NVC86F/NVC96F SET_PB_SEGMENT_EXTENDED_BASE:
			 * GP_ENTRY0[24:8] carries 57-bit pushbuffer VA bits [56:40]. */
			batch_pb_ext_base = ((u64)((gpe[0] >> 8) & 0x1ffffu)) << 40;
			cur = (cur + 1u) % entries;
			steps++;
			continue;
		}
		pb_va = (mdev_is_v3(m) ? batch_pb_ext_base : 0ULL) |
			((u64)(gpe[1] & 0xffu) << 32) | (u64)(gpe[0] & ~3u);
		if (dw > 65536u) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: dw=%u gpe=[0x%x,0x%x]\n",
					    m->vm_id, dw, gpe[0], gpe[1]);
			ok_all = false;
			break;
		}
		if (dw > 0u && !vgpu_ce_batch_try_skip_dw_v1(m->ce_batch_state, dw)) {
			u32 stack_pb[64];
			u32 *pb;
			struct vgpu_ce_pb_memo *memo = NULL;
			bool pb_heap = false;
			uint32_t dirty_u32 = 0u;
			int32_t s_rc;

			if (dw <= ARRAY_SIZE(stack_pb)) {
				pb = stack_pb;
			} else {
				pb = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
				if (!pb) {
					ok_all = false;
					break;
				}
				pb_heap = true;
			}
			/* The padding entries all name one small pushbuffer, and Windows
			 * submits others many times: read each once per scan. Every entry
			 * is still scanned. */
			if (m->ce_pb_memo && dw <= VGPU_CE_PB_MEMO_DW)
				memo = &m->ce_pb_memo[hash_64(pb_va, ilog2(VGPU_CE_PB_MEMO_CNT))];
			if (memo && memo->scan == m->ce_pb_scan && memo->va == pb_va &&
			    memo->dw == dw) {
				memcpy(pb, memo->pb, (size_t)dw * 4u);
			} else if (mdev_ce_rw_va(m, ch, pb_va, pb, (size_t)dw * 4u, false)) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: CE guard fail: pb read va=0x%llx dw=%u\n",
						    m->vm_id, pb_va, dw);
				if (pb_heap)
					kvfree(pb);
				ok_all = false;
				break;
			} else if (memo) {
				/* Taken before the scan, which may rewrite pb in place. */
				memcpy(memo->pb, pb, (size_t)dw * 4u);
				memo->va = pb_va;
				memo->dw = dw;
				memo->scan = m->ce_pb_scan;
			}
			{
				/* Reuse per-mdev scratch under chan_lock so clean pushbuffers avoid
				 * per-PB original-copy heap allocations on the doorbell hot path. */
				if (m->ce_orig_scratch_dw < dw) {
					size_t new_dw = max_t(size_t, dw, 256u);
					u32 *nb = kvmalloc_array(new_dw, sizeof(u32), GFP_KERNEL);
					if (!nb) {
						if (pb_heap)
							kvfree(pb);
						ok_all = false;
						break;
					}
					kvfree(m->ce_orig_scratch);
					m->ce_orig_scratch = nb;
					m->ce_orig_scratch_dw = new_dw;
				}
				memcpy(m->ce_orig_scratch, pb, (size_t)dw * 4u);
				s_rc = vgpu_ce_scan_pb_v1(m->ce_batch_state, &scan_ops, pb, dw, &dirty_u32);
				if (s_rc != VGPU_OK) {
					if (pb_heap)
						kvfree(pb);
					ok_all = false;
					break;
				}
				if (dirty_u32) {
					u32 *orig_copy = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
					if (!orig_copy) {
						if (pb_heap)
							kvfree(pb);
						ok_all = false;
						break;
					}
					memcpy(orig_copy, m->ce_orig_scratch, (size_t)dw * 4u);
					spb = kmalloc(sizeof(*spb), GFP_KERNEL);
					if (!spb) {
						kvfree(orig_copy);
						if (pb_heap)
							kvfree(pb);
						ok_all = false;
						break;
					}
					spb->pb_va = pb_va;
					spb->dw = dw;
					spb->orig_pb = orig_copy;
					if (pb_heap) {
						spb->pb = pb;
						pb_heap = false;
					} else {
						spb->pb = kvmalloc_array(dw, sizeof(u32), GFP_KERNEL);
						if (!spb->pb) {
							kvfree(orig_copy);
							kfree(spb);
							ok_all = false;
							break;
						}
						memcpy(spb->pb, pb, (size_t)dw * 4u);
					}
					list_add_tail(&spb->lnode, &staged_pbs);
				}
			}
			if (pb_heap)
				kvfree(pb);
		}
		cur = (cur + 1u) % entries;
		steps++;
	}

	memset(&sum, 0, sizeof(sum));
	(void)vgpu_ce_batch_finish_v1(m->ce_batch_state, &sum,
				      m->ce_batch_dirty_pages, ARRAY_SIZE(m->ce_batch_dirty_pages),
				      m->ce_batch_miss_vas, ARRAY_SIZE(m->ce_batch_miss_vas));
	if (n_seen && rescans < VGPU_CE_RING_RESCANS &&
	    !mdev_ce_ring_unchanged(m, ch, seen, start, n_seen, entries)) {
		mdev_free_staged_pbs(&staged_pbs);
		mdev_free_staged_pres(&staged_pres);
		rescans++;
		steps = 0u;
		ok_all = true;
		goto rescan;
	}
	/* The journal sees a changed entry, but not a changed pushbuffer behind an entry that
	 * stayed the same. The skip count of such a batch is that of the old contents. Once
	 * the GPU has fetched all entries before `start`, no method is open there (see
	 * mdev_ce_journal_check), so try without it before failing. */
	if (!ok_all && !drop_carry && !again && !ch->is_phys_ce &&
	    init_regs.carry_non_ce_skip && gp_get < entries &&
	    (gp_get + entries - start) % entries <= n_new) {
		pr_info_ratelimited("vgpu_rs[vm%u]: tok=0x%x scan failed with skip count %u, from=%u get=%u put=%u, trying 0\n",
				    m->vm_id, ch->work_token, init_regs.carry_non_ce_skip,
				    start, gp_get, gp_put);
		mdev_free_staged_pbs(&staged_pbs);
		mdev_free_staged_pres(&staged_pres);
		drop_carry = true;
		steps = 0u;
		ok_all = true;
		goto rescan;
	}
	/* Not filled in yet? The caller waits without chan_lock and comes back. Nothing is
	 * rung meanwhile, so this is safe for every reason. */
	if (!ok_all && retry_sem && !retry_sem->ring_last) {
		retry_sem->needed = true;
		retry_sem->ring = true;
		mdev_free_staged_pbs(&staged_pbs);
		mdev_free_staged_pres(&staged_pres);
		kvfree(seen);
		return true;
	}
	if (!ok_all && sum.fail_reason != 0u) {
		pr_warn_ratelimited("vgpu_rs[vm%u]: CE Rust guard fail reason=%u w0=0x%llx w1=0x%llx tok=0x%x from=%u at=%u put=%u get=%u carry=%u batches=%u\n",
				    m->vm_id, sum.fail_reason, sum.fail_word0, sum.fail_word1,
				    ch->work_token, start, (start + steps) % entries, gp_put, gp_get,
				    init_regs.carry_non_ce_skip,
				    ch->jr ? ch->jr->cnt : 0u);
		mdev_ce_guard_fail_chan(m, ch);
	}

	/* If an unsatisfied leading ACQUIRE blocked PT pre-copy OR guards a currently-unmapped
	 * DST_VIRT (cross-channel paging fence), abort cleanly without committing so the caller
	 * can wait for the semaphore with chan_lock unlocked (deadlock-free), mirror the newly
	 * landed PTE path, and re-translate once satisfied. */
	if (ok_all && retry_sem && !retry_sem->ring_only && sum.batch_unsat_acq &&
	    (sum.batch_unapplied_pt || sum.miss_va_cnt > 0u) && sum.unsat_sva) {
		u64 rpa = 0;
		bool rsys = false;
		if (!mdev_chan_gmmu_walk(m, ch, sum.unsat_sva, &rpa, &rsys)) {
			u32 mi;
			retry_sem->needed = true;
			retry_sem->is_va_miss = (sum.miss_va_cnt > 0u);
			retry_sem->pa = rpa;
			retry_sem->is_sys = rsys;
			retry_sem->val = sum.unsat_want;
			retry_sem->miss_va_cnt = min_t(u32, sum.miss_va_cnt, ARRAY_SIZE(retry_sem->miss_vas));
			for (mi = 0; mi < retry_sem->miss_va_cnt; mi++)
				retry_sem->miss_vas[mi] = m->ce_batch_miss_vas[mi];
			mdev_free_staged_pbs(&staged_pbs);
			mdev_free_staged_pres(&staged_pres);
			kvfree(seen);
			return true;
		}
	}

	/* Never write pre-copied PTEs into guest VRAM over PRAMIN (eliminates
	 * host-vs-BAR1/GPU write races, Astra R4 #8): hand staged_pres to the
	 * doorbell pre-sync path as host-exclusive RAM overlays applied during
	 * Verus VAS mirroring, AND keep batch_unapplied_pt=1 so post-CE sync
	 * reconciles with real hardware-CE-written guest VRAM. */
	if (!ok_all) {
		mdev_free_staged_pbs(&staged_pbs);
		mdev_free_staged_pres(&staged_pres);
		kvfree(seen);
		return false;
	}
	if (!list_empty(&staged_pres)) {
		if (out_staged_pres) {
			list_splice_tail_init(&staged_pres, out_staged_pres);
			sum.batch_pre_copied = 1u;
			sum.batch_unapplied_pt = 1u;
		} else {
			mdev_free_staged_pres(&staged_pres);
			sum.batch_pre_copied = 0u;
			sum.batch_unapplied_pt = 1u;
		}
	}
	if (out_staged_pbs) {
		list_splice_tail_init(&staged_pbs, out_staged_pbs);
	} else if (!mdev_commit_staged_pbs(m, ch, &staged_pbs)) {
		kvfree(seen);
		return false;
	}

	if (again)
		mdev_ce_journal_keep(ch->jr, (u32)(again - ch->jr->b));
	mdev_ce_journal_add(ch, seen, start, n_seen, init_pb_ext_base, &init_regs);
	seen = NULL;

	/* Commit persistent channel CE register state + dirty page tracking. */
	ch->ce_subch_mask = sum.regs.subch_mask;
	ch->ce_addr_domain_flags = sum.regs.addr_domain_flags;
	ch->ce_src_pm = sum.regs.src_pm;
	ch->ce_dst_pm = sum.regs.dst_pm;
	ch->ce_in_hi = sum.regs.in_hi;
	ch->ce_in_lo = sum.regs.in_lo;
	ch->ce_out_hi = sum.regs.out_hi;
	ch->ce_out_lo = sum.regs.out_lo;
	ch->ce_pitch_in = sum.regs.pitch_in;
	ch->ce_pitch_out = sum.regs.pitch_out;
	ch->ce_line_len = sum.regs.line_len;
	ch->ce_line_cnt = sum.regs.line_cnt;
	ch->ce_remap_ca = sum.regs.remap_ca;
	ch->ce_remap_cb = sum.regs.remap_cb;
	ch->ce_remap_comp = sum.regs.remap_comp;
	ch->ce_sem_hi = sum.regs.ce_sem_hi;
	ch->ce_sem_lo = sum.regs.ce_sem_lo;
	ch->ce_sem_pay = sum.regs.ce_sem_pay;
	ch->host_sem_hi = sum.regs.host_sem_hi;
	ch->host_sem_lo = sum.regs.host_sem_lo;
	ch->host_sem_pay = sum.regs.host_sem_pay;
	ch->host_sem_pay_hi = sum.regs.host_sem_pay_hi;
	ch->host_sem_hi2 = sum.regs.host_sem_hi2;
	ch->host_sem_lo2 = sum.regs.host_sem_lo2;
	ch->host_sem_pay2 = sum.regs.host_sem_pay2;
	ch->ce_dst_blk_size = sum.regs.dst_blk_size;
	ch->ce_dst_width = sum.regs.dst_width;
	ch->ce_dst_height = sum.regs.dst_height;
	ch->ce_dst_depth = sum.regs.dst_depth;
	ch->ce_dst_layer = sum.regs.dst_layer;
	ch->ce_dst_origin = sum.regs.dst_origin;
	ch->ce_src_blk_size = sum.regs.src_blk_size;
	ch->ce_src_width = sum.regs.src_width;
	ch->ce_src_height = sum.regs.src_height;
	ch->ce_src_depth = sum.regs.src_depth;
	ch->ce_src_layer = sum.regs.src_layer;
	ch->ce_src_origin = sum.regs.src_origin;
	ch->last_gp_put = cur;
	ch->gp_pb_ext_base = batch_pb_ext_base;
	ch->carry_non_ce_skip = sum.regs.carry_non_ce_skip;
	}

	if (sum.batch_dirty_full) {
		mdev_mark_pt_full_resync(m);
		ch->ce_dirty_full = true;
	} else {
		u32 di;
		for (di = 0; di < sum.dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, m->ce_batch_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, m->ce_batch_dirty_pages[di]);
		}
		for (di = 0; di < sum.miss_va_cnt; di++)
			mdev_mark_va_path_dirty(m, ch, m->ce_batch_miss_vas[di]);
	}
	if (sum.batch_dirty_bar) {
		ch->ce_dirty_bar = true;
		atomic_inc(&m->bar_tlb_gen);
	}
	if (sum.batch_touched_pt || sum.batch_did_phys) {
		ch->ce_sem_valid = sum.batch_sem_valid != 0u;
		ch->ce_sem_va = sum.batch_sem_va;
		ch->ce_sem_val = sum.batch_sem_val;
	}
	if (out_touched_pt)
		*out_touched_pt = sum.batch_touched_pt != 0u;
	if (out_did_phys)
		*out_did_phys = sum.batch_did_phys != 0u;
	if (out_pre_copied)
		*out_pre_copied = sum.batch_pre_copied != 0u;
	if (out_unapplied_pt)
		*out_unapplied_pt = sum.batch_unapplied_pt != 0u;
	return true;

err_seen:
	kvfree(seen);
	return false;
}

/* -------------------------------------------------------------------------
 * PR #4: Host-Owned Immutable Physical-CE Shadow Submission Path
 *   - One-copy from guest PB -> host RO shadow_pb
 *   - One publication point (`mdev_shadow_commit_and_ring_locked`) shared by
 *     immediate and deferred pre-sync paths
 *   - Trusted retirement exclusively via host-owned completion_page
 * ------------------------------------------------------------------------- */

static bool mdev_chan_has_pending_fence_locked(struct vgpu_rs_mdev *m, u32 chan_idx)
{
	u32 fi, cap;

	if (!m || !m->fence_q || !vgpu_fence_queue_has_pending(m->fence_q))
		return false;
	cap = vgpu_fence_queue_capacity();
	for (fi = 0; fi < cap; fi++) {
		struct vgpu_pending_fence pf;
		if (vgpu_fence_queue_get(m->fence_q, fi, &pf) == 1 &&
		    pf.chan_idx == chan_idx)
			return true;
	}
	return false;
}

static void mdev_maybe_clear_idle_shadow_phys_sys_locked(struct vgpu_rs_mdev *m,
							 struct vgpu_guest_chan *ch)
{
	struct vgpu_ce_shadow_stats st;
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->active || !ch->shadow || !ch->shadow->ring)
		return;
	if (ch->phys_sys_cnt == 0u && !ch->phys_sys_overflow)
		return;
	if (ch->pending_submit_seq != 0ULL || ch->ce_dirty_state != 0u)
		return;
	ci = (u32)(ch - m->chans);
	if (ci >= ARRAY_SIZE(m->chans) || mdev_chan_has_pending_fence_locked(m, ci))
		return;
	if (vgpu_ce_shadow_stats_v1(ch->shadow->ring, &st) == VGPU_OK &&
	    st.lease_count == 0u) {
		ch->phys_sys_cnt = 0u;
		ch->phys_sys_overflow = false;
	}
}

static u32 mdev_reap_shadow_chan_locked(struct vgpu_rs_mdev *m,
					struct vgpu_guest_chan *ch)
{
	struct vgpu_ce_shadow_retire ret;

	lockdep_assert_held(&m->chan_lock);
	if (!ch || !ch->active || !ch->shadow)
		return 0u;
	memset(&ret, 0, sizeof(ret));
	if (vgpu_ce_shadow_reap(ch->shadow, m->generation, ch->submit.incarnation, &ret) != VGPU_OK)
		return 0u;
	if (ret.retired_count > 0u) {
		vgpu_fault_note_toctou_completed(m->vm_id, vgpu_ce_shadow_read_completed_seq(ch->shadow));
		/* mdev_shadow_claim_gpes_locked() has already advanced the guest's GP_GET. */
	}
	mdev_maybe_clear_idle_shadow_phys_sys_locked(m, ch);
	return ret.retired_count;
}

void mdev_drain_idle_shadow_phys_sys(struct vgpu_rs_mdev *m)
{
	u32 ci;

	lockdep_assert_held(&m->chan_lock);
	if (!m)
		return;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		struct vgpu_guest_chan *ch = &m->chans[ci];
		struct vgpu_ce_shadow_stats st;
		u32 tries;

		if (!ch->active || !ch->shadow || !ch->shadow->ring)
			continue;
		if (ch->phys_sys_cnt == 0u && !ch->phys_sys_overflow)
			continue;
		(void)mdev_reap_shadow_chan_locked(m, ch);
		if (ch->phys_sys_cnt == 0u && !ch->phys_sys_overflow)
			continue;
		for (tries = 0; tries < 1000u; tries++) {
			(void)mdev_reap_shadow_chan_locked(m, ch);
			if (ch->phys_sys_cnt == 0u && !ch->phys_sys_overflow)
				break;
			if (vgpu_ce_shadow_stats_v1(ch->shadow->ring, &st) != VGPU_OK ||
			    st.lease_count == 0u)
				break;
			if (tries < 200u)
				udelay(2);
			else
				usleep_range(50, 100);
		}
		mdev_maybe_clear_idle_shadow_phys_sys_locked(m, ch);
	}
}

void mdev_reap_all_shadows(struct vgpu_rs_mdev *m)
{
	u32 ci;

	if (!m || atomic_read(&m->shadow_chan_cnt) == 0)
		return;
	if (!mutex_trylock(&m->chan_lock))
		return;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		if (m->chans[ci].active && m->chans[ci].shadow)
			(void)mdev_reap_shadow_chan_locked(m, &m->chans[ci]);
	}
	mutex_unlock(&m->chan_lock);
}

static void mdev_shadow_apply_regs_locked(struct vgpu_rs_mdev *m,
					  struct vgpu_guest_chan *ch,
					  const struct vgpu_ce_batch_summary *sum,
					  u32 guest_gp_put,
					  u64 next_pb_ext_base,
					  const u64 *owned_dirty_pages,
					  u32 owned_dirty_cnt,
					  bool owned_dirty_full)
{
	ch->ce_subch_mask = sum->regs.subch_mask;
	ch->ce_addr_domain_flags = sum->regs.addr_domain_flags;
	ch->ce_src_pm = sum->regs.src_pm;
	ch->ce_dst_pm = sum->regs.dst_pm;
	ch->ce_in_hi = sum->regs.in_hi;
	ch->ce_in_lo = sum->regs.in_lo;
	ch->ce_out_hi = sum->regs.out_hi;
	ch->ce_out_lo = sum->regs.out_lo;
	ch->ce_pitch_in = sum->regs.pitch_in;
	ch->ce_pitch_out = sum->regs.pitch_out;
	ch->ce_line_len = sum->regs.line_len;
	ch->ce_line_cnt = sum->regs.line_cnt;
	ch->ce_remap_ca = sum->regs.remap_ca;
	ch->ce_remap_cb = sum->regs.remap_cb;
	ch->ce_remap_comp = sum->regs.remap_comp;
	ch->ce_sem_hi = sum->regs.ce_sem_hi;
	ch->ce_sem_lo = sum->regs.ce_sem_lo;
	ch->ce_sem_pay = sum->regs.ce_sem_pay;
	ch->host_sem_hi = sum->regs.host_sem_hi;
	ch->host_sem_lo = sum->regs.host_sem_lo;
	ch->host_sem_pay = sum->regs.host_sem_pay;
	ch->host_sem_pay_hi = sum->regs.host_sem_pay_hi;
	ch->host_sem_hi2 = sum->regs.host_sem_hi2;
	ch->host_sem_lo2 = sum->regs.host_sem_lo2;
	ch->host_sem_pay2 = sum->regs.host_sem_pay2;
	ch->ce_dst_blk_size = sum->regs.dst_blk_size;
	ch->ce_dst_width = sum->regs.dst_width;
	ch->ce_dst_height = sum->regs.dst_height;
	ch->ce_dst_depth = sum->regs.dst_depth;
	ch->ce_dst_layer = sum->regs.dst_layer;
	ch->ce_dst_origin = sum->regs.dst_origin;
	ch->ce_src_blk_size = sum->regs.src_blk_size;
	ch->ce_src_width = sum->regs.src_width;
	ch->ce_src_height = sum->regs.src_height;
	ch->ce_src_depth = sum->regs.src_depth;
	ch->ce_src_layer = sum->regs.src_layer;
	ch->ce_src_origin = sum->regs.src_origin;
	ch->last_gp_put = guest_gp_put;
	ch->gp_pb_ext_base = next_pb_ext_base;
	ch->carry_non_ce_skip = 0u;

	if (owned_dirty_full || sum->batch_dirty_full) {
		mdev_mark_pt_full_resync(m);
		ch->ce_dirty_full = true;
	} else if (owned_dirty_pages) {
		u32 di;
		for (di = 0; di < owned_dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, owned_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, owned_dirty_pages[di]);
		}
	} else {
		u32 di;
		for (di = 0; di < sum->dirty_cnt; di++) {
			mdev_mark_pt_page_dirty(m, m->ce_batch_dirty_pages[di]);
			mdev_chan_note_ce_dirty_page(ch, m->ce_batch_dirty_pages[di]);
		}
		for (di = 0; di < sum->miss_va_cnt; di++)
			mdev_mark_va_path_dirty(m, ch, m->ce_batch_miss_vas[di]);
	}
	if (sum->batch_dirty_bar) {
		ch->ce_dirty_bar = true;
		atomic_inc(&m->bar_tlb_gen);
	}
}

static void mdev_shadow_write_gp_get(struct vgpu_rs_mdev *m,
				     struct vgpu_guest_chan *ch, u32 gp_get)
{
	u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;

	(void)mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &gp_get, 4, true);
}

/* Tell the guest that its entries up to `guest_gp_put` are fetched, and check that
 * they still are what was copied.
 *
 * Windows takes back entries that the GPU cannot have fetched yet: it lowers GP_PUT
 * or overwrites them with NOPs. It decides by GP_GET. The copy in the shadow ring
 * counts as fetched, so GP_GET has to move before the copy can run. The guest writes
 * its ring and then reads GP_GET; this side writes GP_GET and then reads the ring, so
 * at least one of the two sees the other. Returns false if the guest was first. */
static bool mdev_shadow_claim_gpes_locked(struct vgpu_rs_mdev *m,
					  struct vgpu_guest_chan *ch,
					  u32 guest_gp_put)
{
	struct vgpu_ce_shadow_chan *sc = ch->shadow;
	u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
	u32 entries = sc->guest_gpe_cap;
	u32 cur = ch->last_gp_put, put = 0u, j = 0u;
	bool same = true;

	lockdep_assert_held(&m->chan_lock);
	if (!uaddr ||
	    mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &guest_gp_put, 4, true))
		return false;
	mb();
	if (mdev_guest_mem_rw(m, uaddr + 0x8cu, ch->userd_is_sys, &put, 4, false) ||
	    put >= entries ||
	    (put + entries - cur) % entries < (guest_gp_put + entries - cur) % entries)
		same = false;
	while (same && cur != guest_gp_put) {
		u32 avail = (guest_gp_put > cur) ? (guest_gp_put - cur) : (entries - cur);
		u32 n = min_t(u32, avail, 64u);

		if (mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)cur * 8ULL,
				  sc->snap_gpe_raw, (size_t)n * 8u, false))
			same = false;
		for (; same && j < sc->snap_cnt && sc->snap_gpes[j].ring_idx >= cur &&
		       sc->snap_gpes[j].ring_idx < cur + n; j++) {
			const u32 *e = &sc->snap_gpe_raw[(sc->snap_gpes[j].ring_idx - cur) * 2u];

			same = e[0] == sc->snap_gpes[j].gpe0 && e[1] == sc->snap_gpes[j].gpe1;
		}
		cur = (cur + n) % entries;
	}
	if (!same)
		mdev_shadow_write_gp_get(m, ch, ch->last_gp_put);
	return same;
}

/* Single irrevocable publication point for shadowed physical-CE channels
 * (shared by BOTH immediate and deferred pre-sync paths). Caller holds chan_lock. */
static bool mdev_shadow_commit_and_ring_locked(struct vgpu_rs_mdev *m,
					       struct vgpu_guest_chan *ch,
					       const struct vgpu_doorbell_ticket *tk,
					       const struct vgpu_ce_batch_summary *sum,
					       u32 guest_gp_put,
					       u64 next_pb_ext_base,
					       u32 host_tok,
					       u64 *io_overlay_seq,
					       bool use_staged_dirty)
{
	struct vgpu_rs_dev *d = m->parent;
	struct vgpu_ce_shadow_chan *sc = ch ? ch->shadow : NULL;
	u32 hw_put = 0;

	lockdep_assert_held(&m->chan_lock);
	if (!sc || !sc->ring || !sc->hw_userd_cpu)
		return false;
	if (m->teardown_quarantined ||
	    (m->rel_fsm && vgpu_release_state(m->rel_fsm) != VGPU_REL_STATE_ACTIVE) ||
	    m->mmu_flush_pending ||
	    m->ce_reconcile_pending != 0u ||
	    ((sum->batch_touched_pt || sum->batch_did_phys) && ch->ce_dirty_state != 0u) ||
	    ch->submit.lifecycle != VGPU_CHAN_LC_ACTIVE ||
	    ch->submit.incarnation != tk->incarnation ||
	    tk->seq <= ch->submit.last_committed_seq ||
	    ch->submit.mirror_epoch < tk->required_mirror_epoch)
		return false;

	if (!mdev_shadow_claim_gpes_locked(m, ch, guest_gp_put))
		return false;

	if (vgpu_chan_submit_commit_doorbell(&ch->submit, tk) != 1u ||
	    vgpu_ce_shadow_publish_v1(sc->ring, m->generation, ch->submit.incarnation,
				      tk->seq, &hw_put) != VGPU_OK) {
		mdev_shadow_write_gp_get(m, ch, ch->last_gp_put);
		return false;
	}

	/* Irrevocable publication: commit channel state, order PB/GPE -> hw_userd -> doorbell. */
	if (use_staged_dirty)
		mdev_shadow_apply_regs_locked(m, ch, sum, guest_gp_put,
					      next_pb_ext_base,
					      sc->staged_dirty_pages, sc->staged_dirty_cnt,
					      sc->staged_dirty_full);
	else
		mdev_shadow_apply_regs_locked(m, ch, sum, guest_gp_put,
					      next_pb_ext_base, NULL, 0u, false);
	ch->ce_ever_rung = true;
	/* Next shadow batch MUST emit the 5-dword prefix restoring sticky guest
	 * host_sem_* registers before its first guest method (Astra PR4 R5 #1). */
	ch->shadow_sem_restore_pending = true;
	if (sc->snap_gated)
		sc->gate_seq = tk->seq;
	sc->staged_valid = false;
	if (sum->batch_touched_pt || sum->batch_did_phys) {
		ch->ce_dirty_put = guest_gp_put;
		ch->ce_dirty_seq = tk->seq;
		ch->ce_dirty_overlay_seq = io_overlay_seq ? *io_overlay_seq : 0ULL;
		if (io_overlay_seq)
			*io_overlay_seq = 0ULL;
		ch->ce_dirty_unapplied_pt = (sum->batch_unapplied_pt != 0u ||
					     (sum->batch_touched_pt != 0u && !sum->batch_pre_copied));
		ch->ce_dirty_state = 1u;
		if (sum->batch_touched_pt)
			atomic_set(&m->pt_vram_dirty, 1);
	}
	dma_wmb();
	WRITE_ONCE(((u32 *)sc->hw_userd_cpu)[0x8c / 4], hw_put);
	wmb();
	mdev_note_doorbell(m);
	vgpu_rs_phys_write32(d, d->chip.reg_vf_doorbell, host_tok);
	return true;
}

/* Unified checked post-completion VAS reconciliation finisher (Astra PR #4 R3 #3).
 * Caller MUST already hold `pending_claims` increments on `m->ce_reconcile_pending`
 * obtained from `mdev_consume_completed_dirty_owner_locked` under `chan_lock`,
 * and MUST NOT hold `chan_lock` on entry. */
void mdev_finish_ce_reconcile(struct vgpu_rs_mdev *m, u32 pending_claims)
{
	int rec_rc;

	if (pending_claims == 0u)
		return;
	rec_rc = mdev_sync_all_vas(m);

	if (rec_rc == 0 &&
	    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_RECONCILE_FAIL))
		rec_rc = -EIO;

	mutex_lock(&m->chan_lock);
	if (rec_rc != 0) {
		/* Close admission & quarantine BEFORE decrementing reconcile_pending
		 * and waking waiters so no waiter can submit against stale PTs! */
		if (m->rel_fsm)
			(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
		m->teardown_quarantined = true;
		m->mmu_flush_pending = true;
		vgpu_fault_note_reconcile_quarantined();
		pr_err("vgpu_rs[vm%u]: post-CE VAS reconciliation failed rc=%d — closing admission & quarantining\n",
		       m->vm_id, rec_rc);
	}
	if (m->ce_reconcile_pending >= pending_claims)
		m->ce_reconcile_pending -= pending_claims;
	else
		m->ce_reconcile_pending = 0u;
	if (m->ce_reconcile_pending == 0u) {
		if (rec_rc == 0 && !m->mmu_flush_pending &&
		    !m->teardown_quarantined) {
			u32 ri;
			for (ri = 0; ri < ARRAY_SIZE(m->chans); ri++) {
				struct vgpu_guest_chan *rch = &m->chans[ri];
				if (rch->active &&
				    rch->submit.lifecycle == VGPU_CHAN_LC_ACTIVE)
					(void)vgpu_chan_submit_note_flushed(&rch->submit,
									    m->mirror_epoch);
			}
		}
		wake_up_all(&m->reconcile_wq);
	}
	mutex_unlock(&m->chan_lock);
}

/* Unified checked post-completion overlay retirement & VAS reconciliation helper
 * shared by BOTH shadowed waiter and doorbell re-entry paths (Astra PR #4 R1/R3 #3).
 * Uses `mdev_consume_completed_dirty_owner_locked` so `(incarnation, seq)` is
 * claimed AT MOST ONCE across drain, waiter, and re-entry. */
static void mdev_complete_ce_reconcile(struct vgpu_rs_mdev *m,
				       u32 wait_ci,
				       u64 wait_incarnation,
				       u64 wait_seq,
				       bool wait_unapplied_pt)
{
	bool need_reconcile = false;

	mutex_lock(&m->chan_lock);
	if (wait_ci < ARRAY_SIZE(m->chans) &&
	    m->chans[wait_ci].active &&
	    m->chans[wait_ci].ce_dirty_state != 0u &&
	    m->chans[wait_ci].submit.incarnation == wait_incarnation &&
	    m->chans[wait_ci].ce_dirty_seq == wait_seq) {
		need_reconcile = mdev_consume_completed_dirty_owner_locked(
			m, &m->chans[wait_ci], wait_unapplied_pt);
	}
	mutex_unlock(&m->chan_lock);

	if (need_reconcile)
		mdev_finish_ce_reconcile(m, 1u);
}

bool mdev_is_shadow_token(struct vgpu_rs_mdev *m, u32 host_tok)
{
	u32 ci;
	bool is_sh = false;

	mutex_lock(&m->chan_lock);
	for (ci = 0; ci < m->chan_hi_water; ci++) {
		if (m->chans[ci].active && m->chans[ci].token_bound &&
		    m->chans[ci].work_token == host_tok) {
			is_sh = (m->chans[ci].shadow != NULL);
			break;
		}
	}
	mutex_unlock(&m->chan_lock);
	return is_sh;
}

/* After a driver reset Windows clears USERD and starts the ring at slot 0 again,
 * without freeing the channel. GP_PUT alone looks like a wrap then, and up to half a
 * ring of old entries would run. Only this side writes GP_GET, always as last_gp_put,
 * so a GP_GET of 0 means a restart. */
static bool mdev_shadow_ring_restarted(struct vgpu_rs_mdev *m,
				       struct vgpu_guest_chan *ch, u32 gp_put)
{
	u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
	u32 get, i;

	for (i = 0; i < 2u; i++) {
		if (mdev_guest_mem_rw(m, uaddr + 0x88u, ch->userd_is_sys, &get, 4, false))
			return false;
		if (get == 0u)
			return true;
		if (gp_put != 0u)
			return false;
		udelay(20); /* The guest may be between the two words. */
	}
	return false;
}

/* True while the last SYNC=WAIT entry still holds back the guest's GPFIFO. */
static bool mdev_shadow_gated(const struct vgpu_ce_shadow_chan *sc)
{
	return sc->gate_seq != 0ULL &&
	       vgpu_ce_shadow_read_completed_seq(sc) < sc->gate_seq;
}

void mdev_handle_shadow_ce_doorbell(struct vgpu_rs_mdev *m, u32 host_tok,
					   bool pinned_target, u32 target_ci,
					   u64 target_incarnation, u64 target_gen)
{
	struct vgpu_ce_batch_summary sum;
	struct vgpu_ce_retry_sem rsem;
	struct vgpu_doorbell_ticket tk;
	LIST_HEAD(staged_pres);
	u32 retry;
	u32 ring_pressure_waits = 0;
	u32 rescan_rounds = 0;
	u32 hold_rounds = 0;
	u32 gate_rounds = 0;
	u32 read_rounds = 0;

	for (retry = 0; retry < 4000u && !fatal_signal_pending(current); retry++) {
		struct vgpu_guest_chan *ch = NULL;
		struct vgpu_ce_shadow_chan *sc = NULL;
		u32 ci = 0, guest_gp_put = 0, entries = 0, cur = 0;
		u32 snap_cnt = 0, nonempty_cnt = 0, total_dw = 0, need_gpes = 0;
		u32 pb_cursor = 0, gpe_out_idx = 0, inst_cnt = 0, j;
		u64 this_seq = 0, overlay_seq = 0, pre_dma_gen = 0;
		u64 batch_pb_ext_base = 0;
		u64 wait_incarnation = 0;
		u32 wait_ci = 0;
		bool need_pre_sync = false;
		bool wait_backpressure = false;
		bool committed = false;
		bool wait_trusted = false;
		bool wait_unapplied_pt = false;
		bool need_restore = false;
		bool split = false, writes = false, needs_tables = false;
		bool invalidated = false;
		bool gated = false, full = false;
		bool ok_all = true;
		int rd_rc = 0;
		struct vgpu_ce_chan_regs init_regs;
		struct vgpu_ce_shadow_reservation res;
		struct vgpu_ce_scan_cb_ctx cb_ctx;
		struct vgpu_ce_scan_ops scan_ops;
		u32 restore_pb[VGPU_CE_SHADOW_RESTORE_PB_DW];
		u32 restore_dw = 0;
		u32 comp_pb[VGPU_CE_SHADOW_COMP_PB_DW];
		u32 comp_dw = 0;
		u32 overhead_dw = 0;
		u64 ce_t0;
		int32_t rrc;

		memset(&sum, 0, sizeof(sum));
		memset(&rsem, 0, sizeof(rsem));
		memset(&tk, 0, sizeof(tk));
		memset(&init_regs, 0, sizeof(init_regs));
		memset(&res, 0, sizeof(res));

		mutex_lock(&m->chan_lock);
		if (!mdev_hw_admitted_locked(m)) {
			mutex_unlock(&m->chan_lock);
			return;
		}
		if (pinned_target) {
			if (m->generation == target_gen &&
			    target_ci < ARRAY_SIZE(m->chans) &&
			    m->chans[target_ci].active &&
			    m->chans[target_ci].token_bound &&
			    m->chans[target_ci].work_token == host_tok &&
			    m->chans[target_ci].submit.incarnation == target_incarnation) {
				ci = target_ci;
				ch = &m->chans[ci];
				sc = ch->shadow;
			}
		} else {
			for (ci = 0; ci < m->chan_hi_water; ci++) {
				if (m->chans[ci].active && m->chans[ci].token_bound &&
				    m->chans[ci].work_token == host_tok) {
					ch = &m->chans[ci];
					sc = ch->shadow;
					break;
				}
			}
		}
		if (!ch || !sc || !sc->ring || !m->ce_batch_state || !mdev_slice_lease_valid(m)) {
			mutex_unlock(&m->chan_lock);
			return;
		}
		if (!ch->mirror_installed ||
		    ch->submit.lifecycle != VGPU_CHAN_LC_ACTIVE) {
			mutex_unlock(&m->chan_lock);
			pr_warn_ratelimited("vgpu_rs[vm%u]: BLOCKED SHADOW DOORBELL tok=0x%x (unmirrored/lc=%u)\n",
					    m->vm_id, host_tok, ch->submit.lifecycle);
			return;
		}
		if (ch->pending_submit_seq != 0ULL) {
			/* Latch demand for the active incarnation so the current pre-sync
			 * owner rescans guest GP_PUT right after committing or aborting
			 * without requiring a third doorbell (Astra PR #4 Round-2 #9). */
			ch->rescan_requested = true;
			mutex_unlock(&m->chan_lock);
			return;
		}
		ch->rescan_requested = false;

		/* Reap any completed leases first so ring space and guest GP_GET are fresh. */
		(void)mdev_reap_shadow_chan_locked(m, ch);
		if (ch->ce_dirty_state != 0u &&
		    vgpu_ce_shadow_read_completed_seq(sc) >= ch->ce_dirty_seq) {
			/* Reconcile an earlier dirty owner that finished after its waiter timed out
			 * BEFORE evaluating or publishing any new submission (Astra PR #4 Round-2 #6). */
			u32 r_ci = ci;
			u64 r_inc = ch->submit.incarnation;
			u64 r_seq = ch->ce_dirty_seq;
			bool r_unapp = ch->ce_dirty_unapplied_pt;
			mutex_unlock(&m->chan_lock);
			mdev_complete_ce_reconcile(m, r_ci, r_inc, r_seq, r_unapp);
			continue;
		}

		if (mdev_shadow_gated(sc)) {
			/* The guest may still change every entry after the gate. */
			ch->rescan_requested = true;
			if (gate_rounds >= 20u) {
				if (!READ_ONCE(m->rescan_work_stop))
					schedule_work(&m->shadow_rescan_work);
				mutex_unlock(&m->chan_lock);
				return;
			}
			gate_rounds++;
			mutex_unlock(&m->chan_lock);
			udelay(5);
			continue;
		}

		/* Snapshot guest USERD.GP_PUT once. */
		{
			u64 uaddr = ch->userd_active ? ch->userd_active : ch->userd_base;
			if (mdev_guest_mem_rw(m, uaddr + 0x8cu, ch->userd_is_sys, &guest_gp_put, 4, false)) {
				mutex_unlock(&m->chan_lock);
				pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE fail: userd read uaddr=0x%llx\n",
						    m->vm_id, uaddr);
				return;
			}
			if (guest_gp_put != ch->last_gp_put && !ch->userd_active) {
				ch->userd_active = uaddr;
			} else if (guest_gp_put == ch->last_gp_put && ch->userd_alt && !ch->userd_active) {
				u32 alt_put = 0;
				if (!mdev_guest_mem_rw(m, ch->userd_alt + 0x8cu, ch->userd_is_sys,
						       &alt_put, 4, false) &&
				    alt_put != ch->last_gp_put) {
					guest_gp_put = alt_put;
					ch->userd_active = ch->userd_alt;
				}
			}
		}

		entries = sc->guest_gpe_cap;
		if (guest_gp_put >= entries) {
			mutex_unlock(&m->chan_lock);
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE fail: guest_gp_put=%u >= %u\n",
					    m->vm_id, guest_gp_put, entries);
			return;
		}
		if (ch->last_gp_put != 0u && mdev_shadow_ring_restarted(m, ch, guest_gp_put)) {
			ch->last_gp_put = 0u;
			sc->gate_seq = 0ULL;
		}
		if ((guest_gp_put + entries - ch->last_gp_put) % entries > entries / 2u) {
			/* Windows took back entries after mdev_shadow_claim_gpes_locked()
			 * had checked them, so they run although the guest reuses their
			 * slots. Follow GP_PUT; otherwise the difference looks like a full
			 * ring and every old entry runs again. */
			ch->last_gp_put = guest_gp_put;
			mdev_shadow_write_gp_get(m, ch, guest_gp_put);
		}
		if (guest_gp_put == ch->last_gp_put) {
			mutex_unlock(&m->chan_lock);
			return;
		}

		ce_t0 = ktime_get_ns();
		need_restore = ch->shadow_sem_restore_pending;
		overhead_dw = VGPU_CE_SHADOW_COMP_PB_DW +
			      (need_restore ? VGPU_CE_SHADOW_RESTORE_PB_DW : 0u);

		/* Snapshot all guest GPEs ONCE before reserving or copying pushbuffers,
		 * batching contiguous GPEs in up-to-64-entry chunks to cut VA-walk/PRAMIN churn. */
		cur = ch->last_gp_put;
		batch_pb_ext_base = ch->gp_pb_ext_base;
		while (cur != guest_gp_put && ok_all && !gated && !full) {
			u32 *gpe_buf = sc->snap_gpe_raw;
			u32 avail = (guest_gp_put > cur) ? (guest_gp_put - cur) : (entries - cur);
			u32 chunk_cnt = min_t(u32, avail, 64u);
			u32 gi;

			rd_rc = mdev_ce_rw_va(m, ch, ch->gp_offset + (u64)cur * 8ULL,
					      gpe_buf, (size_t)chunk_cnt * 8u, false);
			if (rd_rc) {
				ok_all = false;
				break;
			}
			for (gi = 0; gi < chunk_cnt; gi++) {
				u32 gpe0 = gpe_buf[gi * 2u];
				u32 gpe1 = gpe_buf[gi * 2u + 1u];
				u64 pb_va;
				u32 dw;

				if (snap_cnt >= VGPU_CE_SHADOW_MAX_BATCH_GPES) {
					full = true;
					break;
				}
				if ((gpe0 & 3u) != 0u || (gpe1 & (1u << 8)) != 0u) {
					pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE reject conditional/reserved GPE=[0x%x,0x%x]\n",
							    m->vm_id, gpe0, gpe1);
					ok_all = false;
					break;
				}
				dw = (gpe1 >> 10) & 0x1fffffu;
				if (dw > 65536u) {
					ok_all = false;
					break;
				}
				if (dw == 0u) {
					/* Allow pure OPCODE_NOP (0) and, on GB202/V3,
					 * NVC86F/NVC96F OPCODE_SET_PB_SEGMENT_EXTENDED_BASE (4)
					 * which supplies 57-bit pushbuffer VA bits [56:40] in
					 * GP_ENTRY0[24:8]. Reject ILLEGAL / CRC control GPEs. */
					if (mdev_is_v3(m) &&
					    (gpe1 & 0x7fffffffu) == 0x04u &&
					    (gpe0 & ~0x01ffff00u) == 0u) {
						batch_pb_ext_base = ((u64)((gpe0 >> 8) & 0x1ffffu)) << 40;
					} else if (gpe0 != 0u || (gpe1 & 0x7fffffffu) != 0u) {
						ok_all = false;
						break;
					}
				} else {
					pb_va = (mdev_is_v3(m) ? batch_pb_ext_base : 0ULL) |
						((u64)(gpe1 & 0xffu) << 32) | (u64)(gpe0 & ~3u);
					if (total_dw > VGPU_CE_SHADOW_PB_CAP_DW - overhead_dw ||
					    dw > VGPU_CE_SHADOW_PB_CAP_DW - overhead_dw - total_dw) {
						if (snap_cnt > 0u)
							full = true;
						else
							ok_all = false;
						break;
					}
					sc->snap_gpes[snap_cnt].gpe0 = gpe0;
					sc->snap_gpes[snap_cnt].gpe1 = gpe1;
					sc->snap_gpes[snap_cnt].pb_va = pb_va;
					sc->snap_gpes[snap_cnt].dw = dw;
					sc->snap_gpes[snap_cnt].rel_off_dw = 0;
					sc->snap_gpes[snap_cnt].ring_idx = cur + gi;
					sc->snap_gpes[snap_cnt].pb_ext_base = batch_pb_ext_base;
					total_dw += dw;
					nonempty_cnt++;
					snap_cnt++;
				}
				if (gpe1 & VGPU_GP_ENTRY1_SYNC_WAIT) {
					/* The GPU fetches nothing after this entry until
					 * the work before it is done. Windows relies on
					 * that: to preempt a waiting packet, it overwrites
					 * the packet's entry with a NOP and submits the
					 * packet again later. An early copy would run it
					 * twice. */
					u32 next = (cur + gi + 1u) % entries;

					gated = true;
					split = next != guest_gp_put;
					guest_gp_put = next;
					break;
				}
			}
			if (full) {
				/* The rescan below submits the rest. */
				guest_gp_put = (cur + gi) % entries;
				split = true;
			}
			cur = (cur + chunk_cnt) % entries;
		}
		if (rd_rc && read_rounds < 100u) {
			/* The guest does not ring again for an entry that this side could
			 * not read, so do not drop it. */
			read_rounds++;
			mutex_unlock(&m->chan_lock);
			usleep_range(100, 300);
			continue;
		}
		if (!ok_all) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE dropped submission tok=0x%x rc=%d put=%u last=%u\n",
					    m->vm_id, host_tok, rd_rc, guest_gp_put, ch->last_gp_put);
			mutex_unlock(&m->chan_lock);
			atomic64_inc(&m->prof_ce_ops);
			atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);
			return;
		}

		/* Copy every guest pushbuffer ONCE; all later steps use this copy. */
		if (m->ce_orig_scratch_dw < total_dw) {
			size_t new_dw = max_t(size_t, total_dw, 256u);
			u32 *nb = kvmalloc_array(new_dw, sizeof(u32), GFP_KERNEL);

			if (nb) {
				kvfree(m->ce_orig_scratch);
				m->ce_orig_scratch = nb;
				m->ce_orig_scratch_dw = new_dw;
			} else {
				ok_all = false;
			}
		}
		total_dw = 0;
		needs_tables = false;
		for (j = 0; j < snap_cnt && ok_all; j++) {
			struct vgpu_ce_shadow_snap_gpe *g = &sc->snap_gpes[j];
			struct vgpu_ce_shadow_snap_gpe *prev = j ? g - 1 : NULL;
			u32 *src = m->ce_orig_scratch + total_dw;
			u32 order;

			g->src_off_dw = total_dw;
			/* Windows pads with runs of entries that name one pushbuffer. */
			if (prev && prev->pb_va == g->pb_va && prev->dw == g->dw) {
				memcpy(src, m->ce_orig_scratch + prev->src_off_dw,
				       (size_t)g->dw * sizeof(u32));
			} else {
				rd_rc = mdev_ce_rw_va(m, ch, g->pb_va, src,
						      (size_t)g->dw * sizeof(u32), false);
				if (rd_rc) {
					ok_all = false;
					break;
				}
			}
			order = vgpu_ce_pb_order_v1(src, g->dw);
			invalidated |= writes && (order & VGPU_CE_PB_INVALIDATES);
			/* A batch that writes page tables must not signal before the mirror
			 * has the new entries: other channels wait for that semaphore and
			 * would run on the old mirror. Nor may it use a mapping that it has
			 * just changed: Windows maps a page, fills it by virtual address and
			 * unmaps it in one batch. End this batch before either; the rescan
			 * below submits the rest after the reconciliation. */
			if (writes && ((order & VGPU_CE_PB_SIGNALS) ||
				       (invalidated && (order & VGPU_CE_PB_USES_VA)))) {
				snap_cnt = j;
				nonempty_cnt = j;
				guest_gp_put = g->ring_idx;
				batch_pb_ext_base = g->pb_ext_base;
				split = true;
				gated = false;
				break;
			}
			writes |= (order & VGPU_CE_PB_WRITES) != 0u;
			needs_tables |= (order & (VGPU_CE_PB_SIGNALS | VGPU_CE_PB_USES_VA)) != 0u;
			total_dw += g->dw;
		}
		if (ok_all && needs_tables && ch->ce_dirty_state != 0u) {
			/* The writes before this signal or virtual access have not completed
			 * yet, for example because they wait for a semaphore. Hold it back. */
			ch->rescan_requested = true;
			if (hold_rounds >= 40u) {
				if (!READ_ONCE(m->rescan_work_stop))
					schedule_work(&m->shadow_rescan_work);
				mutex_unlock(&m->chan_lock);
				return;
			}
			hold_rounds++;
			mutex_unlock(&m->chan_lock);
			usleep_range(200, 500);
			continue;
		}
		if (rd_rc && read_rounds < 100u) {
			/* The guest does not ring again for an entry that this side could
			 * not read, so do not drop it. */
			read_rounds++;
			mutex_unlock(&m->chan_lock);
			usleep_range(100, 300);
			continue;
		}
		if (!ok_all) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE dropped submission tok=0x%x rc=%d put=%u last=%u\n",
					    m->vm_id, host_tok, rd_rc, guest_gp_put, ch->last_gp_put);
			mutex_unlock(&m->chan_lock);
			atomic64_inc(&m->prof_ce_ops);
			atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);
			return;
		}

		sc->snap_cnt = snap_cnt;
		sc->snap_gated = gated;
		total_dw += overhead_dw;
		need_gpes = nonempty_cnt + 1u + (need_restore ? 1u : 0u);

		/* Reserve contiguous unpublished span in Verus-verified CeShadowRing. */
		if (ring_pressure_waits == 0u &&
		    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_RING_PRESSURE)) {
			rrc = VGPU_ERR_AGAIN;
			ring_pressure_waits = 1u;
		} else {
			rrc = vgpu_ce_shadow_reserve_v1(sc->ring, total_dw, need_gpes, guest_gp_put, &res);
		}
		if (rrc == VGPU_ERR_AGAIN) {
			if (retry >= 3999u) {
				/* Bounded backpressure timeout exceeded: fail closed with terminal
				 * channel/VM quarantine instead of silently dropping guest PUT. */
				(void)vgpu_chan_submit_quarantine(&ch->submit);
				if (m->rel_fsm)
					(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
				mutex_unlock(&m->chan_lock);
				pr_err("vgpu_rs[vm%u]: shadow CE ring full timeout on ho=0x%x — quarantining\n",
				       m->vm_id, ch->ho);
				return;
			}
			wait_backpressure = true;
			mutex_unlock(&m->chan_lock);
		} else if (rrc != VGPU_OK) {
			mutex_unlock(&m->chan_lock);
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE deterministic reject rrc=%d dw=%u gpes=%u\n",
					    m->vm_id, rrc, total_dw, need_gpes);
			return;
		}

		if (wait_backpressure) {
			usleep_range(200, 500);
			continue;
		}
		if (ring_pressure_waits != 0u) {
			vgpu_fault_note_ring_pressure_recovered();
			ring_pressure_waits = 0u;
		}

		/* Initialize Verus-backed CE batch scanner from channel sticky regs
		 * via the shared loader so addr_domain_flags always persists across
		 * shadow doorbell boundaries (Astra PR #4 Round-4 #2). */
		mdev_ce_load_init_regs(ch, &init_regs, false);

		inst_cnt = mdev_snapshot_inst_bases(m, m->ce_inst_snap, ARRAY_SIZE(m->ce_inst_snap));
		if (vgpu_ce_batch_init_v1(m->ce_batch_state, &init_regs, 3u,
					  (m->fence_q && vgpu_fence_queue_has_pending(m->fence_q)) ? 1u : 0u,
					  m->slice.base, m->slice.size,
					  m->ce_inst_snap, inst_cnt) != VGPU_OK ||
		    (m->parent && m->parent->chip_detected &&
		     vgpu_ce_batch_set_profile_v1(m->ce_batch_state, m->parent->chip.profile_id) != VGPU_OK)) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mutex_unlock(&m->chan_lock);
			return;
		}

		cb_ctx.m = m;
		cb_ctx.ch = ch;
		cb_ctx.staged_pres = &staged_pres;
		scan_ops.ctx = &cb_ctx;
		scan_ops.pin_gpa = mdev_ce_pin_gpa_cb;
		scan_ops.wait_acquire_sem = mdev_ce_wait_acq_cb;
		scan_ops.walk_chan_va = mdev_ce_walk_va_cb;
		scan_ops.test_bloom = mdev_ce_test_bloom_cb;
		scan_ops.is_host_vram_zero = mdev_ce_vram_zero_cb;
		scan_ops.stage_precopy_sys = mdev_ce_stage_sys_cb;
		scan_ops.stage_precopy_va = mdev_ce_stage_va_cb;
		scan_ops.stage_precopy_fill = mdev_ce_stage_fill_cb;

		/* ONE-COPY: emit optional 5-dword sticky host_sem restore prefix first
		 * (charged to this reservation), then read each guest PB ONCE, validate &
		 * relocate in place, and write into unpublished host shadow_pb span! */
		pb_cursor = res.pb_start_dw;
		if (need_restore) {
			if (vgpu_ce_shadow_build_restore_pb_v1(restore_pb, VGPU_CE_SHADOW_RESTORE_PB_DW,
							       ch->host_sem_lo, ch->host_sem_hi,
							       ch->host_sem_pay, ch->host_sem_pay_hi,
							       &restore_dw) != VGPU_OK ||
			    restore_dw != VGPU_CE_SHADOW_RESTORE_PB_DW ||
			    vgpu_ce_shadow_pb_copy_in(sc, pb_cursor, restore_pb, restore_dw) != 0) {
				ok_all = false;
			} else {
				pb_cursor += restore_dw;
			}
		}
		for (j = 0; j < snap_cnt && ok_all; j++) {
			struct vgpu_ce_shadow_snap_gpe *g = &sc->snap_gpes[j];
			u32 *src = m->ce_orig_scratch + g->src_off_dw;
			uint32_t dirty_u32 = 0u;
			int32_t s_rc;

			s_rc = vgpu_ce_scan_pb_v1(m->ce_batch_state, &scan_ops, src, g->dw, &dirty_u32);
			if (s_rc != VGPU_OK) {
				ok_all = false;
				break;
			}
			if (vgpu_ce_shadow_pb_copy_in(sc, pb_cursor, src, g->dw) != 0) {
				ok_all = false;
				break;
			}
			g->rel_off_dw = pb_cursor - res.pb_start_dw;
			pb_cursor += g->dw;
		}

		(void)vgpu_ce_batch_finish_v1(m->ce_batch_state, &sum,
					      m->ce_batch_dirty_pages, ARRAY_SIZE(m->ce_batch_dirty_pages),
					      m->ce_batch_miss_vas, ARRAY_SIZE(m->ce_batch_miss_vas));
		/* An unmapped DST_VIRT is tracked by its miss VAs; it needs no full resync. */
		if (sum.miss_va_cnt > 0u && sum.miss_va_cnt < ARRAY_SIZE(m->ce_batch_miss_vas) &&
		    sum.dirty_cnt < ARRAY_SIZE(m->ce_batch_dirty_pages))
			sum.batch_dirty_full = 0u;
		atomic64_inc(&m->prof_ce_ops);
		atomic64_add(ktime_get_ns() - ce_t0, &m->prof_ce_ns);

		/* Check unsatisfied leading ACQUIRE retry BEFORE sealing. */
		if (ok_all && retry == 0u && sum.batch_unsat_acq &&
		    (sum.batch_unapplied_pt || sum.miss_va_cnt > 0u) && sum.unsat_sva) {
			u64 rpa = 0;
			bool rsys = false;
			if (!mdev_chan_gmmu_walk(m, ch, sum.unsat_sva, &rpa, &rsys)) {
				u32 mi;
				rsem.needed = true;
				rsem.is_va_miss = (sum.miss_va_cnt > 0u);
				rsem.pa = rpa;
				rsem.is_sys = rsys;
				rsem.val = sum.unsat_want;
				rsem.miss_va_cnt = min_t(u32, sum.miss_va_cnt, ARRAY_SIZE(rsem.miss_vas));
				for (mi = 0; mi < rsem.miss_va_cnt; mi++)
					rsem.miss_vas[mi] = m->ce_batch_miss_vas[mi];
			}
		}

		if (!ok_all || rsem.needed) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			if (!ok_all && sum.fail_reason != 0u) {
				pr_warn_ratelimited("vgpu_rs[vm%u]: SHADOW CE guard reject reason=%u w0=0x%llx w1=0x%llx\n",
						    m->vm_id, sum.fail_reason, sum.fail_word0, sum.fail_word1);
				mdev_ce_guard_fail_chan(m, ch);
			}
			mutex_unlock(&m->chan_lock);
			if (rsem.needed) {
				u32 rtry, rmax = rsem.is_va_miss ? 1500u : 30u;
				u32 mi;

				mdev_db_sem_wait(m, true);
				for (rtry = 0; rtry < rmax && !fatal_signal_pending(current); rtry++) {
					u32 sv = 0;
					if (!mdev_guest_mem_rw(m, rsem.pa, rsem.is_sys, &sv, 4, false) &&
					    (s32)(sv - rsem.val) >= 0)
						break;
					usleep_range(300, 600);
				}
				mdev_db_sem_wait(m, false);
				if (rsem.miss_va_cnt > 0u) {
					mutex_lock(&m->chan_lock);
					for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
						if (m->chans[ci].active && m->chans[ci].token_bound &&
						    m->chans[ci].work_token == host_tok) {
							for (mi = 0; mi < rsem.miss_va_cnt; mi++)
								mdev_mark_va_path_dirty(m, &m->chans[ci], rsem.miss_vas[mi]);
							break;
						}
					}
					mutex_unlock(&m->chan_lock);
					(void)mdev_sync_all_vas(m);
				}
				continue;
			}
			return;
		}

		/* Serialize dirty submissions: never overwrite an active dirty owner's
		 * ce_dirty_seq / ce_dirty_overlay_seq (Astra PR #4 Round-2 #6). */
		if ((sum.batch_touched_pt || sum.batch_did_phys) && ch->ce_dirty_state != 0u) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			if (retry >= 3999u) {
				(void)vgpu_chan_submit_quarantine(&ch->submit);
				if (m->rel_fsm)
					(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
				m->teardown_quarantined = true;
				mutex_unlock(&m->chan_lock);
				pr_err("vgpu_rs[vm%u]: shadow CE dirty owner seq=%llu did not retire — quarantining\n",
				       m->vm_id, ch->ce_dirty_seq);
				return;
			}
			mutex_unlock(&m->chan_lock);
			usleep_range(200, 500);
			continue;
		}

		/* Allocate strictly monotonic sequence & build 9-dword host completion PB
		 * terminating strictly on SEM_EXECUTE (zero trailing commands, Astra PR4 R5 #1). */
		this_seq = ++m->submit_seq;
		if (vgpu_ce_shadow_build_comp_pb_slot_v1(comp_pb, VGPU_CE_SHADOW_COMP_PB_DW,
							 this_seq, sc->slot, &comp_dw) != VGPU_OK ||
		    comp_dw != VGPU_CE_SHADOW_COMP_PB_DW ||
		    vgpu_ce_shadow_pb_copy_in(sc, pb_cursor, comp_pb, comp_dw) != 0) {
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			mutex_unlock(&m->chan_lock);
			return;
		}

		gpe_out_idx = res.gpe_start;
		if (need_restore) {
			u32 rg0 = 0, rg1 = 0;
			if (vgpu_ce_shadow_rebuild_gpe_slot_v1(sc->ring, res.res_id, sc->slot,
							       0u, 0u, 0u,
							       restore_dw, &rg0, &rg1) != VGPU_OK ||
			    vgpu_ce_shadow_gpe_write(sc, gpe_out_idx, rg0, rg1) != 0) {
				ok_all = false;
			} else {
				gpe_out_idx = (gpe_out_idx + 1u) % VGPU_CE_SHADOW_GPE_CAP;
			}
		}
		for (j = 0; j < snap_cnt && ok_all; j++) {
			struct vgpu_ce_shadow_snap_gpe *g = &sc->snap_gpes[j];
			u32 hg0 = 0, hg1 = 0;

			if (vgpu_ce_shadow_rebuild_gpe_slot_v1(sc->ring, res.res_id, sc->slot,
							       g->gpe0, g->gpe1,
							       g->rel_off_dw,
							       g->dw, &hg0, &hg1) != VGPU_OK ||
			    vgpu_ce_shadow_gpe_write(sc, gpe_out_idx, hg0, hg1) != 0) {
				ok_all = false;
				break;
			}
			gpe_out_idx = (gpe_out_idx + 1u) % VGPU_CE_SHADOW_GPE_CAP;
		}
		if (ok_all) {
			u32 cg0 = 0, cg1 = 0;
			u32 comp_rel_off_dw = pb_cursor - res.pb_start_dw;
			if (vgpu_ce_shadow_rebuild_gpe_slot_v1(sc->ring, res.res_id, sc->slot,
							       0u, 0u, comp_rel_off_dw,
							       comp_dw, &cg0, &cg1) != VGPU_OK ||
			    vgpu_ce_shadow_gpe_write(sc, gpe_out_idx, cg0, cg1) != 0 ||
			    vgpu_ce_shadow_seal_v1(sc->ring) != VGPU_OK)
				ok_all = false;
		}
		if (!ok_all) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE rebuild/seal rejected snap_cnt=%u res_id=%llu\n",
					    m->vm_id, snap_cnt, res.res_id);
			(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mdev_free_staged_pres(&staged_pres);
			mutex_unlock(&m->chan_lock);
			return;
		}

		/* Test-only post-seal TOCTOU probe: poison the GUEST's original PB with
		 * NVC56F_ILLEGAL (method 0x0004) AFTER host shadow_pb is sealed and BEFORE
		 * ringing hardware. If hardware ever re-fetched guest memory, GA102 would
		 * immediately fault with ILLEGAL_METHOD; instead it runs only shadow_pb! */
		if (snap_cnt > 0u && sc->snap_gpes[0].dw >= 2u &&
		    vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_POST_SEAL_TOCTOU)) {
			u32 poison[2] = { 0x20010001u, 0xdeadbeefu }; /* NVC56F_ILLEGAL */
			if (mdev_ce_rw_va(m, ch, sc->snap_gpes[0].pb_va, poison, sizeof(poison), true) == 0) {
				dma_wmb();
				vgpu_fault_note_toctou_mutated(m->vm_id, this_seq);
				wait_trusted = true;
			}
		}

		if (!list_empty(&staged_pres)) {
			sum.batch_pre_copied = 1u;
			sum.batch_unapplied_pt = 1u;
		}

		tk.incarnation = ch->submit.incarnation;
		tk.seq = this_seq;
		tk.required_mirror_epoch = m->mirror_epoch;
		tk.pre_sync_ok = 1u;
		tk.vm_quarantined = 0u;
		wait_ci = ci;
		wait_incarnation = ch->submit.incarnation;
		wait_trusted = wait_trusted || (sum.batch_touched_pt != 0u || sum.batch_did_phys != 0u);
		wait_unapplied_pt = (sum.batch_unapplied_pt != 0u ||
				     (sum.batch_touched_pt != 0u && !sum.batch_pre_copied));

		if (sum.batch_pre_copied ||
		    m->mmu_flush_pending ||
		    m->ce_reconcile_pending != 0u ||
		    ch->submit.mirror_epoch < m->mirror_epoch ||
		    vgpu_fault_peek(m->vm_id, m->generation, VGPU_FAULT_UNMAP_DURING_PREP)) {
			u32 di;
			need_pre_sync = true;
			pre_dma_gen = m->dma_unmap_gen;
			ch->pending_submit_seq = this_seq;
			ch->pending_submit_canceled = false;
			sc->staged_res = res;
			sc->staged_guest_put = guest_gp_put;
			sc->staged_seq = this_seq;
			sc->staged_valid = true;
			/* Copy bounded dirty-page summary into ticket-owned storage BEFORE
			 * unlocking chan_lock so another channel's scan can NEVER clobber
			 * our dirty set; fall back conservatively to full resync on overflow. */
			for (di = 0; di < sum.miss_va_cnt; di++)
				mdev_mark_va_path_dirty(m, ch, m->ce_batch_miss_vas[di]);
			if (sum.batch_dirty_full ||
			    sum.dirty_cnt > ARRAY_SIZE(sc->staged_dirty_pages)) {
				sc->staged_dirty_full = true;
				sc->staged_dirty_cnt = 0u;
			} else {
				sc->staged_dirty_full = false;
				sc->staged_dirty_cnt = sum.dirty_cnt;
				for (di = 0; di < sum.dirty_cnt; di++)
					sc->staged_dirty_pages[di] = m->ce_batch_dirty_pages[di];
			}
			mutex_unlock(&m->chan_lock);
		} else {
			committed = mdev_shadow_commit_and_ring_locked(m, ch, &tk, &sum,
								       guest_gp_put, batch_pb_ext_base,
								       host_tok, NULL, false);
			if (!committed)
				(void)vgpu_ce_shadow_abort_unpublished_v1(sc->ring);
			mutex_unlock(&m->chan_lock);
		}

		if (need_pre_sync) {
			int pre_rc;
			bool hold_pending = false;
			bool injected_unmap = false;
			u32 pre_hw_put = 0, pre_leases = 0;

			if (!list_empty(&staged_pres)) {
				struct vgpu_ce_staged_pre *sp, *sp_tmp;
				overlay_seq = this_seq;
				mutex_lock(&m->pt_lock);
				list_for_each_entry_safe(sp, sp_tmp, &staged_pres, lnode) {
					u64 g_lo = (sp->h_pa >= m->slice.base) ? (sp->h_pa - m->slice.base) : 0ULL;
					u64 pg = g_lo & ~0xfffULL;
					u64 last_pg = (g_lo + (sp->len ? sp->len - 1ULL : 0ULL)) & ~0xfffULL;
					sp->owner_seq = overlay_seq;
					sp->chan_idx = wait_ci;
					sp->chan_incarnation = wait_incarnation;
					list_move_tail(&sp->lnode, &m->ce_pre_overlays);
					while (pg <= last_pg) {
						mdev_mark_pt_page_dirty(m, pg);
						if (pg > last_pg - 0x1000ULL)
							break;
						pg += 0x1000ULL;
					}
				}
				mutex_unlock(&m->pt_lock);
			}
			if (READ_ONCE(m->ce_reconcile_pending) != 0u)
				wait_event_timeout(m->reconcile_wq,
						   READ_ONCE(m->ce_reconcile_pending) == 0u,
						   msecs_to_jiffies(2000));
			pre_rc = mdev_sync_all_vas(m);

			mutex_lock(&m->chan_lock);
			if (pre_rc == 0 && m->mmu_flush_pending) {
				mutex_unlock(&m->chan_lock);
				pre_rc = mdev_sync_all_vas(m);
				mutex_lock(&m->chan_lock);
			}
			if (vgpu_fault_consume(m->vm_id, m->generation, VGPU_FAULT_UNMAP_DURING_PREP)) {
				m->dma_unmap_gen++;
				injected_unmap = true;
				if (wait_ci < ARRAY_SIZE(m->chans) && m->chans[wait_ci].shadow) {
					struct vgpu_ce_shadow_chan *psc = m->chans[wait_ci].shadow;
					struct vgpu_ce_shadow_stats st_pre;
					if (psc->hw_userd_cpu)
						pre_hw_put = READ_ONCE(((const u32 *)psc->hw_userd_cpu)[0x8c / 4]);
					if (psc->ring && vgpu_ce_shadow_stats_v1(psc->ring, &st_pre) == VGPU_OK)
						pre_leases = st_pre.lease_count;
				}
			}
			if (wait_ci < ARRAY_SIZE(m->chans)) {
				struct vgpu_guest_chan *pch = &m->chans[wait_ci];
				bool owns = (pch->active && pch->shadow &&
					     pch->submit.incarnation == wait_incarnation &&
					     pch->pending_submit_seq == this_seq);
				bool canceled = pch->pending_submit_canceled ||
						(m->dma_unmap_gen != pre_dma_gen);

				tk.required_mirror_epoch = m->mirror_epoch;
				tk.pre_sync_ok = (pre_rc == 0 && !m->mmu_flush_pending) ? 1u : 0u;
				if (owns && !canceled && pre_rc == 0 && !m->mmu_flush_pending &&
				    pch->token_bound && pch->work_token == host_tok)
					committed = mdev_shadow_commit_and_ring_locked(m, pch, &tk, &sum,
										       guest_gp_put, batch_pb_ext_base,
										       host_tok, &overlay_seq, true);
				if (committed) {
					pch->pending_submit_seq = 0ULL;
					pch->pending_submit_canceled = false;
				} else if (owns) {
					(void)vgpu_ce_shadow_abort_unpublished_v1(pch->shadow->ring);
					pch->shadow->staged_valid = false;
					if (injected_unmap) {
						u32 post_hw_put = 0, post_leases = 0, post_pb_used = 0;
						struct vgpu_ce_shadow_stats st_post;
						if (pch->shadow->hw_userd_cpu)
							post_hw_put = READ_ONCE(((const u32 *)pch->shadow->hw_userd_cpu)[0x8c / 4]);
						if (pch->shadow->ring &&
						    vgpu_ce_shadow_stats_v1(pch->shadow->ring, &st_post) == VGPU_OK) {
							post_leases = st_post.lease_count;
							post_pb_used = st_post.pb_used_dw;
						}
						vgpu_fault_note_unmap_prep_abort(post_hw_put - pre_hw_put,
										 post_leases - pre_leases,
										 post_pb_used);
					}
					if (overlay_seq) {
						hold_pending = true;
					} else {
						pch->pending_submit_seq = 0ULL;
						pch->pending_submit_canceled = false;
					}
				}
			}
			mutex_unlock(&m->chan_lock);

			if (!committed && overlay_seq) {
				int ev_rc;
				mdev_detach_ce_pre_overlays(m, overlay_seq);
				overlay_seq = 0ULL;
				ev_rc = mdev_sync_all_vas(m);
				if (ev_rc != 0) {
					mutex_lock(&m->chan_lock);
					if (m->rel_fsm)
						(void)vgpu_release_step(m->rel_fsm, VGPU_REL_OP_QUARANTINE, 0u);
					m->teardown_quarantined = true;
					mutex_unlock(&m->chan_lock);
				}
				if (hold_pending) {
					mutex_lock(&m->chan_lock);
					if (wait_ci < ARRAY_SIZE(m->chans) &&
					    m->chans[wait_ci].pending_submit_seq == this_seq) {
						m->chans[wait_ci].pending_submit_seq = 0ULL;
						m->chans[wait_ci].pending_submit_canceled = false;
					}
					mutex_unlock(&m->chan_lock);
				}
			}
		}

		/* Trusted completion wait for PT / physical CE batches (reads ONLY host comp_cpu). */
		if (committed && wait_trusted) {
			bool done = false;
			u32 polls;

			for (polls = 0; polls < 4000u && !fatal_signal_pending(current); polls++) {
				u64 cseq = 0;
				mutex_lock(&m->chan_lock);
				if (wait_ci < ARRAY_SIZE(m->chans) &&
				    m->chans[wait_ci].active &&
				    m->chans[wait_ci].shadow &&
				    m->chans[wait_ci].submit.incarnation == wait_incarnation) {
					cseq = vgpu_ce_shadow_read_completed_seq(m->chans[wait_ci].shadow);
					if (cseq >= this_seq) {
						(void)mdev_reap_shadow_chan_locked(m, &m->chans[wait_ci]);
						done = true;
					}
				} else {
					done = true;
				}
				mutex_unlock(&m->chan_lock);
				if (done)
					break;
				if (polls < 40u)
					udelay(10);
				else
					usleep_range(50, 150);
			}

			if (done) {
				mdev_complete_ce_reconcile(m, wait_ci, wait_incarnation,
							   this_seq, wait_unapplied_pt);
			} else {
				/* Timeout after publication: NEVER abort or reclaim lease!
				 * Retain lease until trusted completion or confirmed isolation. */
				u32 ip0 = 0, ip1 = 0, hgg = 0, hgp = 0;
				u64 d3 = 0, d2 = 0, d1 = 0, d0 = 0, pt0 = 0;
				mutex_lock(&m->chan_lock);
				if (wait_ci < ARRAY_SIZE(m->chans) && m->chans[wait_ci].shadow) {
					struct vgpu_ce_shadow_chan *dsc = m->chans[wait_ci].shadow;
					if (dsc->hw_inst_cpu) {
						ip0 = get_unaligned_le32((const u8 *)dsc->hw_inst_cpu + 0x200u);
						ip1 = get_unaligned_le32((const u8 *)dsc->hw_inst_cpu + 0x204u);
					}
					if (dsc->hw_userd_cpu) {
						hgg = READ_ONCE(((const u32 *)dsc->hw_userd_cpu)[0x88 / 4]);
						hgp = READ_ONCE(((const u32 *)dsc->hw_userd_cpu)[0x8c / 4]);
					}
					if (dsc->priv_pd3_cpu) d3 = dsc->priv_pd3_cpu[0];
					if (dsc->priv_pd2_cpu) d2 = dsc->priv_pd2_cpu[3];
					if (dsc->priv_pd1_cpu) d1 = dsc->priv_pd1_cpu[511];
					if (dsc->priv_pd0_cpu && dsc->slot < VGPU_CE_SHADOW_SLOT_COUNT)
						d0 = dsc->priv_pd0_cpu[dsc->slot * 2u + 1u];
					if (dsc->priv_pt_cpu)  pt0 = dsc->priv_pt_cpu[0];
				}
				mutex_unlock(&m->chan_lock);
				pr_warn_ratelimited("vgpu_rs[vm%u]: shadow CE seq=%llu completion timeout — retaining lease (ipdb=%08x:%08x gp=%u/%u pd=%llx/%llx/%llx/%llx/%llx)\n",
						    m->vm_id, this_seq, ip1, ip0, hgg, hgp, d3, d2, d1, d0, pt0);
			}
		}

		/* Service any latched second doorbell that arrived while pending_submit_seq
		 * was held so no producer advance is ever lost (Astra PR #4 Round-2/3 #9).
		 * If the bounded inline rescan budget (64) is reached with demand still
		 * latched, serialize schedule_work() with rescan_work_stop under chan_lock
		 * so close/remove cancel_work_sync() can never race a late requeue
		 * (Astra PR #4 Round-4 #3). */
		{
			bool do_rescan = false;

			mutex_lock(&m->chan_lock);
			if (mdev_hw_admitted_locked(m) &&
			    !READ_ONCE(m->rescan_work_stop) &&
			    wait_ci < ARRAY_SIZE(m->chans) &&
			    m->chans[wait_ci].active &&
			    m->chans[wait_ci].submit.incarnation == wait_incarnation &&
			    m->chans[wait_ci].pending_submit_seq == 0ULL &&
			    (m->chans[wait_ci].rescan_requested || split || !committed)) {
				if (rescan_rounds < 64u) {
					m->chans[wait_ci].rescan_requested = false;
					do_rescan = true;
					rescan_rounds++;
				} else {
					m->chans[wait_ci].rescan_requested = true;
					schedule_work(&m->shadow_rescan_work);
				}
			}
			mutex_unlock(&m->chan_lock);
			if (do_rescan) {
				/* Another channel's reconciliation can start between the
				 * preparation and the commit, which then refuses. The guest
				 * does not ring again, so try again here. */
				if (!committed)
					usleep_range(100, 300);
				continue;
			}
		}
		return;
	}
}

void mdev_shadow_rescan_work_fn(struct work_struct *work)
{
	struct vgpu_rs_mdev *m = container_of(work, struct vgpu_rs_mdev, shadow_rescan_work);
	bool gated;
	u32 ci;

again:
	gated = false;
	for (ci = 0; ci < ARRAY_SIZE(m->chans); ci++) {
		u32 tok = 0u;
		bool do_rescan = false;
		u64 inc = 0ULL;
		u64 gen = 0ULL;

		mutex_lock(&m->chan_lock);
		if (READ_ONCE(m->rescan_work_stop) || !mdev_hw_admitted_locked(m)) {
			mutex_unlock(&m->chan_lock);
			return;
		}
		if (m->chans[ci].active &&
		    m->chans[ci].shadow &&
		    m->chans[ci].submit.lifecycle == VGPU_CHAN_LC_ACTIVE &&
		    m->chans[ci].pending_submit_seq == 0ULL &&
		    m->chans[ci].rescan_requested &&
		    mdev_shadow_gated(m->chans[ci].shadow)) {
			gated = true;
		} else if (m->chans[ci].active &&
			   m->chans[ci].shadow &&
			   m->chans[ci].submit.lifecycle == VGPU_CHAN_LC_ACTIVE &&
			   m->chans[ci].pending_submit_seq == 0ULL &&
			   m->chans[ci].rescan_requested) {
			m->chans[ci].rescan_requested = false;
			if (m->chans[ci].token_bound) {
				tok = m->chans[ci].work_token;
				inc = m->chans[ci].submit.incarnation;
				gen = m->generation;
				do_rescan = true;
				/* Account background rescan in active_doorbells BEFORE dropping
				 * chan_lock so teardown and PF-stop drains always wait for it
				 * (Astra PR #4 Round-4 #3). */
				m->active_doorbells++;
			}
		}
		mutex_unlock(&m->chan_lock);

		if (do_rescan) {
			bool sync_ok = true;

			if (mdev_bar1_needs_sync(m) && mdev_sync_bar1_hw(m) != 0)
				sync_ok = false;
			if (sync_ok && READ_ONCE(m->ce_reconcile_pending) != 0u)
				wait_event_timeout(m->reconcile_wq,
						   READ_ONCE(m->ce_reconcile_pending) == 0u,
						   msecs_to_jiffies(2000));
			if (sync_ok) {
				mdev_mark_bar1_mapped_pts_dirty(m);
				if (mdev_sync_all_vas(m) != 0)
					sync_ok = false;
			}
			if (sync_ok)
				mdev_handle_shadow_ce_doorbell(m, tok, true, ci, inc, gen);

			mutex_lock(&m->chan_lock);
			if (m->active_doorbells > 0u)
				m->active_doorbells--;
			if (m->active_doorbells == 0u)
				wake_up_all(&m->doorbell_wq);
			mutex_unlock(&m->chan_lock);
		}
	}
	if (gated) {
		/* No doorbell comes when the gate opens. */
		usleep_range(50, 100);
		goto again;
	}
}
