// SPDX-License-Identifier: MIT
/*
 * mdev_host.c - a share of the GPU for the host itself.
 *
 * The module owns the card, so the host driver cannot bind to it. With host_vram_mb set,
 * the module adds a software PCI host bridge with one function, to which the unmodified
 * nvidia.ko binds. That function is a client like a VM: it has a VRAM slice, a VM ID, a
 * BAR1 slot, a GSP proxy thread, and goes through the same mirrors, scans and RPC checks.
 * What differs is how the driver reaches it:
 *
 *  - Registers. No hypervisor traps BAR0 accesses of the host. RM makes all of them in
 *    six small functions of nvidia.ko, and kprobes send those to the BAR0 emulation.
 *  - BAR1 and BAR3 (BAR2 in RM) lie in the BAR1 slot of the client. The GPU translates
 *    them through the mirrored tables. BAR0 lies behind them: scratch VRAM, for the few
 *    accesses that do not go through those functions.
 *  - Doorbells of UVM and of user space are such accesses. They leave a token in the
 *    scratch page, which a thread polls.
 *  - Memory. The DMA addresses the driver gets are physical addresses. The client may
 *    pin and access only what the driver has mapped for DMA at that time.
 *  - Interrupts come from a software MSI domain.
 *
 * This keeps the bugs of a well-behaved driver from reaching other clients. It is no
 * boundary against the host kernel, which can do anything anyway.
 *
 * The bridge, the MSI domain and the DMA operations follow kernel/vgsp_host_video.c of
 * open-iov.
 */
#include "vgpu_rs_mdev_internal.h"

static unsigned int host_vram_mb;
module_param(host_vram_mb, uint, 0444);
MODULE_PARM_DESC(host_vram_mb, "Give the host a share of the GPU with this much VRAM in MiB, as a virtual PCI device for nvidia.ko: even, at least 1024; x86_64, Turing to Ada, resizable BAR (default 0: none)");

#if defined(CONFIG_X86_64) && LINUX_VERSION_CODE >= KERNEL_VERSION(6, 18, 0) && \
	defined(CONFIG_IRQ_MSI_LIB) && defined(CONFIG_KPROBES) && \
	defined(CONFIG_ARCH_HAS_DMA_OPS) && defined(CONFIG_INTERVAL_TREE) && \
	defined(CONFIG_PREEMPT_COUNT) /* mdev_may_sleep() */

#include <linux/dma-map-ops.h>
#include <linux/interval_tree.h>
#include <linux/irq.h>
#include <linux/irq_work.h>
#include <linux/irqchip/irq-msi-lib.h>
#include <linux/irqdomain.h>
#include <linux/kprobes.h>
#include <linux/list_sort.h>
#include <linux/msi.h>
#include <linux/vmalloc.h>

#define HOST_PCI_DOMAIN_BASE 0x8000
#define HOST_BAR1_OFF        0ULL
#define HOST_BAR3_OFF        VGPU_HOST_BAR1_SIZE
#define HOST_BAR0_OFF        (HOST_BAR3_OFF + VGPU_MDEV_BAR3_SIZE)

/* Replayable faults and access counters: UVM reads GET and PUT here. The share gets no
 * such faults, and zero in both means that the buffers are empty. */
#define HOST_FAULT_OFF       0x00b83000u

/* NVC361 usermode page: doorbell and PTIMER */
#define HOST_USERMODE_OFF    0x00bb0000u
#define HOST_DB_REG          0x90u
#define HOST_TIME0_REG       0x80u
#define HOST_TIME1_REG       0x84u
#define HOST_DB_IDLE         0xffffffffu

/* The slot has one PT_SMALL page per PD0 entry. The mirror uses those of the entries it
 * serves (VGPU_HOST_GUEST_SLOTS), so the ones behind them are free. */
#define HOST_PT_REST         (VGPU_HOST_GUEST_SLOTS + 0u)
#define HOST_PT_USERMODE     (VGPU_HOST_GUEST_SLOTS + 1u)
#define HOST_PAGE_REST       (VGPU_HOST_GUEST_SLOTS + 2u)
#define HOST_PAGE_USERMODE   (VGPU_HOST_GUEST_SLOTS + 3u)
#define HOST_PT_ID           (VGPU_HOST_GUEST_SLOTS + 4u)
#define HOST_PAGE_ID         (VGPU_HOST_GUEST_SLOTS + 5u)
#define HOST_PAGE_FAULT      (VGPU_HOST_GUEST_SLOTS + 6u)

/* Freed DMA mappings are revoked in batches: each batch costs a GPU TLB flush. */
#define HOST_UNMAP_DELAY_MS  50u
#define HOST_UNMAP_PAGES     16384u

struct host_dma_map {
	struct interval_tree_node it; /* whole pages */
	struct list_head lnode;       /* in unmap_pending once it left the tree */
	u64 pa;
	u64 len;
};

struct vgpu_host_share {
	struct pci_sysdata sysdata; /* bus->sysdata: must be the first member */
	struct vgpu_rs_dev *d;
	struct vgpu_rs_mdev *m;
	u64 bar_phys;               /* of the BAR1 slot */

	struct resource window;
	struct resource busn;
	struct pci_host_bridge *bridge;
	struct pci_dev *vpdev;
	struct notifier_block bus_nb;
	bool bus_nb_on;
	bool mod_ref;               /* a driver is bound */

	struct irq_domain *msi_domain;
	unsigned int msi_virq;
	struct irq_work irq_work;

	struct notifier_block mod_nb;
	bool mod_nb_on;
	struct mutex probe_lock;
	bool probes_on;

	struct task_struct *poll;
	void __iomem *usermode;
	atomic_t kick;

	spinlock_t map_lock;        /* all below */
	struct rb_root_cached maps;
	struct list_head unmap_pending;
	u64 unmap_pages;
	u64 inval_lo;               /* being revoked: no new mapping may overlap it */
	u64 inval_hi;
	wait_queue_head_t inval_wq;
	struct delayed_work unmap_work;
};

/* For the register hooks, which get no context. Set before they are armed. */
static struct vgpu_host_share *g_host;

/* -------------------------------------------------------------------------
 * Memory: the client sees what the driver has mapped for DMA
 * ------------------------------------------------------------------------- */

static struct host_dma_map *host_map_overlap(struct vgpu_host_share *hs, u64 lo, u64 hi)
{
	struct interval_tree_node *it;

	lockdep_assert_held(&hs->map_lock);
	it = interval_tree_iter_first(&hs->maps, lo, hi - 1u);
	return it ? container_of(it, struct host_dma_map, it) : NULL;
}

bool mdev_host_one_mapping(struct vgpu_rs_mdev *m, u64 pa, u64 len)
{
	struct vgpu_host_share *hs = m->host;
	struct interval_tree_node *it;
	unsigned long flags;
	bool found = false;

	spin_lock_irqsave(&hs->map_lock, flags);
	for (it = interval_tree_iter_first(&hs->maps, pa, pa + len - 1u); it && !found;
	     it = interval_tree_iter_next(it, pa, pa + len - 1u))
		found = it->start <= pa && it->last >= pa + len - 1u;
	spin_unlock_irqrestore(&hs->map_lock, flags);
	return found;
}

/* Like vfio_pin_pages(). The reference keeps a page the driver frees too early from
 * getting a new owner before the GPU has let go of it. */
int mdev_host_mem_pin(struct vgpu_rs_mdev *m, u64 pa, int npage, struct page **pages)
{
	struct vgpu_host_share *hs = m->host;
	unsigned long flags;
	int i;

	spin_lock_irqsave(&hs->map_lock, flags);
	for (i = 0; i < npage; i++, pa += PAGE_SIZE) {
		struct page *pg;

		if (!host_map_overlap(hs, pa & PAGE_MASK, (pa & PAGE_MASK) + PAGE_SIZE))
			break;
		pg = pfn_to_page(PHYS_PFN(pa));
		/* Fails for slab memory and for tails of allocations without __GFP_COMP.
		 * nvidia.ko makes neither reachable for the GPU. */
		if (!folio_try_get(page_folio(pg))) {
			pr_warn_ratelimited("vgpu_rs[vm%u]: page 0x%llx has no reference count\n",
					    m->vm_id, pa);
			break;
		}
		pages[i] = pg;
	}
	spin_unlock_irqrestore(&hs->map_lock, flags);
	return i ? i : -EFAULT;
}

void mdev_host_mem_unpin(struct vgpu_rs_mdev *m, u64 pa, int npage)
{
	int i;

	for (i = 0; i < npage; i++)
		folio_put(page_folio(pfn_to_page(PHYS_PFN(pa) + i)));
}

/* Like vfio_dma_rw(). Works in any context. */
int mdev_host_mem_rw(struct vgpu_rs_mdev *m, u64 pa, void *buf, size_t len, bool write)
{
	struct vgpu_host_share *hs = m->host;

	while (len) {
		size_t off = offset_in_page(pa);
		size_t n = min_t(size_t, len, PAGE_SIZE - off);
		unsigned long flags;
		void *va;

		/* The lock keeps the page mapped, and so allocated, during the copy. */
		spin_lock_irqsave(&hs->map_lock, flags);
		if (!host_map_overlap(hs, pa - off, pa - off + PAGE_SIZE)) {
			spin_unlock_irqrestore(&hs->map_lock, flags);
			return -EFAULT;
		}
		va = kmap_local_page(pfn_to_page(PHYS_PFN(pa)));
		if (write)
			memcpy(va + off, buf, n);
		else
			memcpy(buf, va + off, n);
		kunmap_local(va);
		spin_unlock_irqrestore(&hs->map_lock, flags);
		pa += n;
		buf += n;
		len -= n;
	}
	return 0;
}

static struct vgpu_host_share *host_of_dev(struct device *dev)
{
	return container_of((struct pci_sysdata *)to_pci_dev(dev)->bus->sysdata,
			    struct vgpu_host_share, sysdata);
}

static bool host_inval_overlaps(struct vgpu_host_share *hs, u64 lo, u64 hi)
{
	unsigned long flags;
	bool ov;

	spin_lock_irqsave(&hs->map_lock, flags);
	ov = lo < hs->inval_hi && hs->inval_lo < hi;
	spin_unlock_irqrestore(&hs->map_lock, flags);
	return ov;
}

static int host_map_add(struct vgpu_host_share *hs, u64 pa, u64 len)
{
	struct host_dma_map *n;
	unsigned long flags;
	u64 lo, hi;

	if (!len || pa + len < pa)
		return -EINVAL;
	lo = pa & PAGE_MASK;
	hi = PAGE_ALIGN(pa + len);
	if (!pfn_valid(PHYS_PFN(lo)) || !pfn_valid(PHYS_PFN(hi - 1u)) ||
	    is_zone_device_page(pfn_to_page(PHYS_PFN(lo))))
		return -EOPNOTSUPP;
	n = kzalloc(sizeof(*n), GFP_ATOMIC | __GFP_NOWARN);
	if (!n)
		return -ENOMEM;
	n->it.start = lo;
	n->it.last = hi - 1u;
	n->pa = pa;
	n->len = len;

	spin_lock_irqsave(&hs->map_lock, flags);
	while (lo < hs->inval_hi && hs->inval_lo < hi) {
		/* The driver mapped this page before, and the GPU is just losing it. */
		spin_unlock_irqrestore(&hs->map_lock, flags);
		if (!preemptible()) {
			kfree(n);
			return -EBUSY;
		}
		wait_event(hs->inval_wq, !host_inval_overlaps(hs, lo, hi));
		spin_lock_irqsave(&hs->map_lock, flags);
	}
	interval_tree_insert(&n->it, &hs->maps);
	spin_unlock_irqrestore(&hs->map_lock, flags);
	return 0;
}

static void host_map_del(struct vgpu_host_share *hs, u64 pa, u64 len)
{
	struct interval_tree_node *it;
	unsigned long flags;
	u64 pages;

	spin_lock_irqsave(&hs->map_lock, flags);
	for (it = interval_tree_iter_first(&hs->maps, pa, pa); it;
	     it = interval_tree_iter_next(it, pa, pa)) {
		struct host_dma_map *n = container_of(it, struct host_dma_map, it);

		if (n->pa != pa || n->len != len)
			continue;
		interval_tree_remove(it, &hs->maps);
		list_add_tail(&n->lnode, &hs->unmap_pending);
		hs->unmap_pages += (it->last + 1u - it->start) >> PAGE_SHIFT;
		pages = hs->unmap_pages;
		spin_unlock_irqrestore(&hs->map_lock, flags);
		if (pages >= HOST_UNMAP_PAGES)
			mod_delayed_work(system_unbound_wq, &hs->unmap_work, 0);
		else
			queue_delayed_work(system_unbound_wq, &hs->unmap_work,
					   msecs_to_jiffies(HOST_UNMAP_DELAY_MS));
		return;
	}
	spin_unlock_irqrestore(&hs->map_lock, flags);
	pr_warn_ratelimited("vgpu_rs: host share: unmap of unknown DMA range 0x%llx+0x%llx\n",
			    pa, len);
}

/* Take [lo, hi) from the GPU. False if a pin that covers it also covers memory that is
 * mapped now: the caller tries again later, and the pin keeps the pages until then. */
static bool host_revoke(struct vgpu_host_share *hs, u64 lo, u64 hi)
{
	u64 elo = lo, ehi = hi;
	unsigned long flags;
	bool busy;

	if (!mdev_pin_envelope(hs->m, &elo, &ehi))
		return true;
	spin_lock_irqsave(&hs->map_lock, flags);
	busy = host_map_overlap(hs, elo, ehi) != NULL;
	if (!busy) {
		hs->inval_lo = elo;
		hs->inval_hi = ehi;
	}
	spin_unlock_irqrestore(&hs->map_lock, flags);
	if (busy)
		return false;

	mdev_client_dma_unmap(hs->m, lo, hi - lo);

	spin_lock_irqsave(&hs->map_lock, flags);
	hs->inval_lo = 0ULL;
	hs->inval_hi = 0ULL;
	spin_unlock_irqrestore(&hs->map_lock, flags);
	wake_up_all(&hs->inval_wq);
	return true;
}

static bool host_range_mapped(struct vgpu_host_share *hs, u64 lo, u64 hi)
{
	unsigned long flags;
	bool mapped;

	spin_lock_irqsave(&hs->map_lock, flags);
	mapped = host_map_overlap(hs, lo, hi) != NULL;
	spin_unlock_irqrestore(&hs->map_lock, flags);
	return mapped;
}

static int host_map_cmp(void *priv, const struct list_head *a, const struct list_head *b)
{
	u64 pa = list_entry(a, struct host_dma_map, lnode)->it.start;
	u64 pb = list_entry(b, struct host_dma_map, lnode)->it.start;

	return pa < pb ? -1 : pa > pb;
}

static void host_unmap_work_fn(struct work_struct *work)
{
	struct vgpu_host_share *hs = container_of(to_delayed_work(work),
						  struct vgpu_host_share, unmap_work);
	struct host_dma_map *n, *tmp;
	LIST_HEAD(todo);
	LIST_HEAD(keep);
	unsigned long flags;

	spin_lock_irqsave(&hs->map_lock, flags);
	list_splice_init(&hs->unmap_pending, &todo);
	hs->unmap_pages = 0ULL;
	spin_unlock_irqrestore(&hs->map_lock, flags);

	list_sort(NULL, &todo, host_map_cmp);
	while (!list_empty(&todo)) {
		LIST_HEAD(run);
		u64 lo, hi;
		bool ok;

		n = list_first_entry(&todo, struct host_dma_map, lnode);
		lo = n->it.start;
		hi = lo;
		/* Each revoke stops the GPU's translations for a moment, and pages rarely lie
		 * side by side: take all up to the next address that is mapped now. */
		list_for_each_entry_safe(n, tmp, &todo, lnode) {
			if (n->it.start > hi && host_range_mapped(hs, hi, n->it.start))
				break;
			hi = max_t(u64, hi, n->it.last + 1u);
			list_move_tail(&n->lnode, &run);
		}
		ok = host_revoke(hs, lo, hi);
		list_for_each_entry_safe(n, tmp, &run, lnode) {
			if (ok || host_revoke(hs, n->it.start, n->it.last + 1u)) {
				list_del(&n->lnode);
				kfree(n);
			}
		}
		list_splice_tail(&run, &keep);
		cond_resched();
	}

	/* The next unmap runs this again. */
	spin_lock_irqsave(&hs->map_lock, flags);
	list_splice(&keep, &hs->unmap_pending);
	spin_unlock_irqrestore(&hs->map_lock, flags);
}

static dma_addr_t host_dma_map_phys(struct device *dev, phys_addr_t phys, size_t size,
				    enum dma_data_direction dir, unsigned long attrs)
{
	if ((attrs & DMA_ATTR_MMIO) || host_map_add(host_of_dev(dev), phys, size))
		return DMA_MAPPING_ERROR;
	return phys;
}

static void host_dma_unmap_phys(struct device *dev, dma_addr_t addr, size_t size,
				enum dma_data_direction dir, unsigned long attrs)
{
	host_map_del(host_of_dev(dev), addr, size);
}

static void host_dma_unmap_sg(struct device *dev, struct scatterlist *sgl, int nents,
			      enum dma_data_direction dir, unsigned long attrs)
{
	struct scatterlist *sg;
	int i;

	for_each_sg(sgl, sg, nents, i)
		host_map_del(host_of_dev(dev), sg_dma_address(sg), sg_dma_len(sg));
}

static int host_dma_map_sg(struct device *dev, struct scatterlist *sgl, int nents,
			   enum dma_data_direction dir, unsigned long attrs)
{
	struct scatterlist *sg;
	int i, rc;

	for_each_sg(sgl, sg, nents, i) {
		rc = host_map_add(host_of_dev(dev), sg_phys(sg), sg->length);
		if (rc) {
			host_dma_unmap_sg(dev, sgl, i, dir, attrs);
			return rc == -ENOMEM ? -ENOMEM : -EIO;
		}
		sg_dma_address(sg) = sg_phys(sg);
		sg_dma_len(sg) = sg->length;
	}
	return nents;
}

static void *host_dma_alloc(struct device *dev, size_t size, dma_addr_t *handle, gfp_t gfp,
			    unsigned long attrs)
{
	unsigned int order = get_order(size);
	struct page *pg = alloc_pages_node(dev_to_node(dev), gfp | __GFP_COMP | __GFP_ZERO, order);

	if (!pg)
		return NULL;
	if (host_map_add(host_of_dev(dev), page_to_phys(pg), PAGE_ALIGN(size))) {
		__free_pages(pg, order);
		return NULL;
	}
	*handle = page_to_phys(pg);
	return page_address(pg);
}

static void host_dma_free(struct device *dev, size_t size, void *va, dma_addr_t handle,
			  unsigned long attrs)
{
	host_map_del(host_of_dev(dev), handle, PAGE_ALIGN(size));
	__free_pages(virt_to_page(va), get_order(size));
}

static int host_dma_supported(struct device *dev, u64 mask)
{
	return 1;
}

static u64 host_dma_required_mask(struct device *dev)
{
	return DMA_BIT_MASK(47);
}

static const struct dma_map_ops host_dma_ops = {
	.alloc = host_dma_alloc,
	.free = host_dma_free,
	.map_phys = host_dma_map_phys,
	.unmap_phys = host_dma_unmap_phys,
	.map_sg = host_dma_map_sg,
	.unmap_sg = host_dma_unmap_sg,
	.dma_supported = host_dma_supported,
	.get_required_mask = host_dma_required_mask,
};

/* -------------------------------------------------------------------------
 * Interrupts
 * ------------------------------------------------------------------------- */

static void host_irq_work_fn(struct irq_work *work)
{
	struct vgpu_host_share *hs = container_of(work, struct vgpu_host_share, irq_work);
	unsigned int virq = READ_ONCE(hs->msi_virq);

	if (virq)
		generic_handle_irq(virq);
}

void mdev_host_inject_irq(struct vgpu_rs_mdev *m)
{
	if (READ_ONCE(m->host->msi_virq))
		irq_work_queue(&m->host->irq_work);
}

static void host_msi_nop(struct irq_data *data)
{
}

static int host_msi_set_affinity(struct irq_data *data, const struct cpumask *dest, bool force)
{
	return -EINVAL;
}

/* Never sent: nothing on the bus reads it. */
static void host_msi_compose_msg(struct irq_data *data, struct msi_msg *msg)
{
	msg->address_lo = 0xfee00000u;
	msg->address_hi = 0u;
	msg->data = data->irq;
}

static struct irq_chip host_msi_chip = {
	.name = "vgpu_rs-host",
	.irq_ack = host_msi_nop,
	.irq_mask = host_msi_nop,
	.irq_unmask = host_msi_nop,
	.irq_compose_msi_msg = host_msi_compose_msg,
	.irq_set_affinity = host_msi_set_affinity,
};

static int host_msi_alloc(struct irq_domain *domain, unsigned int virq, unsigned int nr,
			  void *arg)
{
	struct vgpu_host_share *hs = domain->host_data;

	if (nr != 1u || READ_ONCE(hs->msi_virq))
		return -ENOSPC;
	/* The edge handler runs the handler again if the next interrupt comes meanwhile. */
	irq_domain_set_info(domain, virq, 0, &host_msi_chip, hs, handle_edge_irq, NULL, NULL);
	WRITE_ONCE(hs->msi_virq, virq);
	return 0;
}

static void host_msi_free(struct irq_domain *domain, unsigned int virq, unsigned int nr)
{
	struct vgpu_host_share *hs = domain->host_data;

	WRITE_ONCE(hs->msi_virq, 0u);
	irq_work_sync(&hs->irq_work);
	irq_domain_reset_irq_data(irq_domain_get_irq_data(domain, virq));
}

static const struct irq_domain_ops host_msi_domain_ops = {
	.select = msi_lib_irq_domain_select,
	.alloc = host_msi_alloc,
	.free = host_msi_free,
};

static const struct msi_parent_ops host_msi_parent_ops = {
	.supported_flags = MSI_GENERIC_FLAGS_MASK,
	.required_flags = MSI_FLAG_USE_DEF_DOM_OPS | MSI_FLAG_USE_DEF_CHIP_OPS,
	.chip_flags = MSI_CHIP_FLAG_SET_ACK,
	.bus_select_mask = MATCH_PCI_MSI,
	.prefix = "vgpu_rs-",
	.init_dev_msi_info = msi_lib_init_dev_msi_info,
};

static int host_msi_create(struct vgpu_host_share *hs)
{
	struct irq_domain_info info = {
		.size = 1,
		.ops = &host_msi_domain_ops,
		.host_data = hs,
	};

	info.fwnode = irq_domain_alloc_named_id_fwnode("vgpu_rs-host", hs->sysdata.domain);
	if (!info.fwnode)
		return -ENOMEM;
	hs->msi_domain = msi_create_parent_irq_domain(&info, &host_msi_parent_ops);
	if (!hs->msi_domain) {
		irq_domain_free_fwnode(info.fwnode);
		return -ENOMEM;
	}
	return 0;
}

static void host_msi_destroy(struct vgpu_host_share *hs)
{
	struct fwnode_handle *fn;

	if (!hs->msi_domain)
		return;
	fn = hs->msi_domain->fwnode;
	irq_domain_remove(hs->msi_domain);
	irq_domain_free_fwnode(fn);
	hs->msi_domain = NULL;
}

/* -------------------------------------------------------------------------
 * PCI bridge and configuration space
 * ------------------------------------------------------------------------- */

static int host_cfg_read(struct pci_bus *bus, unsigned int devfn, int where, int size, u32 *val)
{
	struct vgpu_host_share *hs = container_of((struct pci_sysdata *)bus->sysdata,
						  struct vgpu_host_share, sysdata);
	__le32 v = 0;

	if (devfn != 0u || where + size > VGPU_MDEV_CFG_SIZE) {
		PCI_SET_ERROR_RESPONSE(val);
		return PCIBIOS_DEVICE_NOT_FOUND;
	}
	memcpy(&v, hs->m->pci_cfg + where, size);
	*val = le32_to_cpu(v);
	return PCIBIOS_SUCCESSFUL;
}

static int host_cfg_write(struct pci_bus *bus, unsigned int devfn, int where, int size, u32 val)
{
	struct vgpu_host_share *hs = container_of((struct pci_sysdata *)bus->sysdata,
						  struct vgpu_host_share, sysdata);
	__le32 v = cpu_to_le32(val);

	if (devfn != 0u || where + size > VGPU_MDEV_CFG_SIZE)
		return PCIBIOS_DEVICE_NOT_FOUND;
	if (where >= PCI_BASE_ADDRESS_0 && where <= PCI_BASE_ADDRESS_5) {
		static const u64 bar_size[3] = {
			VGPU_MDEV_BAR0_SIZE, VGPU_HOST_BAR1_SIZE, VGPU_MDEV_BAR3_SIZE
		};
		u32 reg = (where - PCI_BASE_ADDRESS_0) / 4u;

		if (size != 4)
			return PCIBIOS_SUCCESSFUL;
		if (!(reg & 1u))
			val = (val & (u32)~(bar_size[reg / 2u] - 1u)) |
			      PCI_BASE_ADDRESS_MEM_TYPE_64 | PCI_BASE_ADDRESS_MEM_PREFETCH;
		put_unaligned_le32(val, hs->m->pci_cfg + where);
		return PCIBIOS_SUCCESSFUL;
	}
	mdev_cfg_write_bytes(hs->m, where, (const u8 *)&v, size);
	return PCIBIOS_SUCCESSFUL;
}

static struct pci_ops host_pci_ops = {
	.read = host_cfg_read,
	.write = host_cfg_write,
};

static void host_cfg_set_bar(struct vgpu_host_share *hs, u32 reg, u64 addr)
{
	put_unaligned_le64(addr | PCI_BASE_ADDRESS_MEM_TYPE_64 | PCI_BASE_ADDRESS_MEM_PREFETCH,
			   hs->m->pci_cfg + PCI_BASE_ADDRESS_0 + reg * 4u);
}

/* The module must stay while a driver is bound: `rmmod` would remove the device from
 * under it, and nvidia.ko waits forever if somebody has it open. */
static int host_bus_notify(struct notifier_block *nb, unsigned long action, void *data)
{
	struct vgpu_host_share *hs = container_of(nb, struct vgpu_host_share, bus_nb);

	if (!hs->vpdev || data != &hs->vpdev->dev)
		return NOTIFY_DONE;
	if (action == BUS_NOTIFY_BIND_DRIVER && !hs->mod_ref) {
		hs->mod_ref = try_module_get(THIS_MODULE);
	} else if ((action == BUS_NOTIFY_UNBOUND_DRIVER ||
		    action == BUS_NOTIFY_DRIVER_NOT_BOUND) && hs->mod_ref) {
		hs->mod_ref = false;
		module_put(THIS_MODULE);
	}
	return NOTIFY_DONE;
}

static int host_pci_create(struct vgpu_host_share *hs)
{
	struct pci_dev *pdev = hs->d->pdev;
	struct pci_host_bridge *bridge;
	int rc;

	hs->window.name = "vgpu_rs host share";
	hs->window.start = hs->bar_phys;
	hs->window.end = hs->bar_phys + (256ULL << 20) - 1u;
	hs->window.flags = pci_resource_flags(pdev, 1) & (IORESOURCE_MEM | IORESOURCE_MEM_64 |
							   IORESOURCE_PREFETCH);
	rc = request_resource(&pdev->resource[1], &hs->window);
	if (rc) {
		hs->window.start = 0;
		return rc;
	}
	host_cfg_set_bar(hs, 0u, hs->bar_phys + HOST_BAR0_OFF);
	host_cfg_set_bar(hs, 2u, hs->bar_phys + HOST_BAR1_OFF);
	host_cfg_set_bar(hs, 4u, hs->bar_phys + HOST_BAR3_OFF);

	bridge = pci_alloc_host_bridge(0);
	if (!bridge)
		return -ENOMEM;
	hs->busn = (struct resource)DEFINE_RES_NAMED(0, 1, "vgpu_rs host share",
						     IORESOURCE_BUS | IORESOURCE_PCI_FIXED);
	bridge->dev.parent = &pdev->dev;
	bridge->ops = &host_pci_ops;
	bridge->busnr = 0;
	bridge->sysdata = &hs->sysdata; /* has the domain number */
	bridge->msi_domain = true;
	dev_set_msi_domain(&bridge->dev, hs->msi_domain);
	pci_add_resource(&bridge->windows, &hs->busn);
	pci_add_resource(&bridge->windows, &hs->window);
	/* As in vmd.c, no pci_lock_rescan_remove() here and on removal: whoever makes the
	 * kernel probe or remove the physical GPU may hold it already. */
	rc = pci_scan_root_bus_bridge(bridge);
	if (rc) {
		pci_free_host_bridge(bridge);
		return rc;
	}
	hs->bridge = bridge;
	dev_set_msi_domain(&bridge->bus->dev, hs->msi_domain);
	hs->vpdev = pci_get_slot(bridge->bus, 0);
	if (!hs->vpdev)
		return -ENODEV;
	/* Keep the addresses set above: the page tables of the slot fix the layout. */
	pci_bus_claim_resources(bridge->bus);
	if (pci_resource_start(hs->vpdev, 0) != hs->bar_phys + HOST_BAR0_OFF ||
	    pci_resource_start(hs->vpdev, 2) != hs->bar_phys + HOST_BAR1_OFF ||
	    pci_resource_start(hs->vpdev, 4) != hs->bar_phys + HOST_BAR3_OFF ||
	    !hs->vpdev->resource[0].parent || !hs->vpdev->resource[2].parent ||
	    !hs->vpdev->resource[4].parent)
		return -EBUSY;
	dev_set_msi_domain(&hs->vpdev->dev, hs->msi_domain);
	hs->vpdev->dev.dma_ops = &host_dma_ops;
	/* nvidia.ko refuses a device without an interrupt line before it enables MSI. */
	hs->vpdev->irq = pdev->irq ? pdev->irq : 11;
	return 0;
}

static void host_pci_destroy(struct vgpu_host_share *hs)
{
	if (hs->bridge) {
		struct pci_bus *bus = hs->bridge->bus;

		pci_stop_root_bus(bus);
		pci_remove_root_bus(bus);
	}
	pci_dev_put(hs->vpdev);
	hs->vpdev = NULL;
	if (hs->bridge)
		pci_free_host_bridge(hs->bridge);
	hs->bridge = NULL;
	if (hs->window.parent)
		release_resource(&hs->window);
}

/* -------------------------------------------------------------------------
 * Register hooks
 * ------------------------------------------------------------------------- */

/* Offset in our BAR0 of register `addr` of the RM mapping `map`, whose first member is
 * the CPU address. Other GPUs of nvidia.ko come here too. */
static bool host_reg_off(const void *map, u32 addr, u32 *off)
{
	const struct vgpu_host_share *hs = READ_ONCE(g_host);
	const void *va = *(void *const *)map;
	u64 pa;

	if (!hs || !is_vmalloc_addr(va))
		return false;
	pa = PFN_PHYS(vmalloc_to_pfn(va)) + offset_in_page(va) + addr;
	if (pa < hs->bar_phys + HOST_BAR0_OFF ||
	    pa >= hs->bar_phys + HOST_BAR0_OFF + VGPU_MDEV_BAR0_SIZE)
		return false;
	*off = (u32)(pa - hs->bar_phys - HOST_BAR0_OFF);
	return true;
}
NOKPROBE_SYMBOL(host_reg_off);

/* These run in place of the function of nvidia.ko, with its arguments and its context. */
#define HOST_REG_FNS(bits, type)							\
static type host_read##bits(void *gpu, const void *map, u32 addr)			\
{											\
	type v = 0;									\
	u32 off;									\
											\
	if (host_reg_off(map, addr, &off))						\
		mdev_bar0_read(g_host->m, off, &v, sizeof(v));				\
	return v;									\
}											\
static void host_write##bits(void *gpu, const void *map, u32 addr, type v)		\
{											\
	u32 off;									\
											\
	if (host_reg_off(map, addr, &off))						\
		mdev_bar0_write(g_host->m, off, &v, sizeof(v));				\
}
HOST_REG_FNS(8, u8)
HOST_REG_FNS(16, u16)
HOST_REG_FNS(32, u32)

struct host_hook {
	struct kprobe kp;
	const char *sym;
	void *fn;
};

static int host_hook_pre(struct kprobe *kp, struct pt_regs *regs)
{
	u32 off;

	if (!host_reg_off((const void *)regs_get_kernel_argument(regs, 1),
			  (u32)regs_get_kernel_argument(regs, 2), &off))
		return 0;
	regs->ip = (unsigned long)container_of(kp, struct host_hook, kp)->fn;
	return 1;
}
NOKPROBE_SYMBOL(host_hook_pre);

/* Keeps the kernel from turning the probe into a jump, which would ignore regs->ip. */
static void host_hook_post(struct kprobe *kp, struct pt_regs *regs, unsigned long flags)
{
}
NOKPROBE_SYMBOL(host_hook_post);

static struct host_hook host_hooks[] = {
	{ .sym = "nvidia:osDevReadReg008", .fn = host_read8 },
	{ .sym = "nvidia:osDevReadReg016", .fn = host_read16 },
	{ .sym = "nvidia:osDevReadReg032", .fn = host_read32 },
	{ .sym = "nvidia:osDevWriteReg008", .fn = host_write8 },
	{ .sym = "nvidia:osDevWriteReg016", .fn = host_write16 },
	{ .sym = "nvidia:osDevWriteReg032", .fn = host_write32 },
};

static void host_hooks_disarm(struct vgpu_host_share *hs)
{
	u32 i;

	mutex_lock(&hs->probe_lock);
	for (i = 0; hs->probes_on && i < ARRAY_SIZE(host_hooks); i++)
		unregister_kprobe(&host_hooks[i].kp);
	hs->probes_on = false;
	mutex_unlock(&hs->probe_lock);
}

static int host_hooks_arm(struct vgpu_host_share *hs)
{
	int rc = 0;
	u32 i;

	mutex_lock(&hs->probe_lock);
	for (i = 0; !hs->probes_on && i < ARRAY_SIZE(host_hooks); i++) {
		struct host_hook *h = &host_hooks[i];

		memset(&h->kp, 0, sizeof(h->kp));
		h->kp.symbol_name = h->sym;
		h->kp.pre_handler = host_hook_pre;
		h->kp.post_handler = host_hook_post;
		rc = register_kprobe(&h->kp);
		if (rc) {
			while (i--)
				unregister_kprobe(&host_hooks[i].kp);
			break;
		}
	}
	if (!rc)
		hs->probes_on = true;
	mutex_unlock(&hs->probe_lock);
	return rc;
}

static int host_mod_notify(struct notifier_block *nb, unsigned long action, void *data)
{
	struct vgpu_host_share *hs = container_of(nb, struct vgpu_host_share, mod_nb);
	const struct module *mod = data;
	int rc;

	if (strcmp(mod->name, "nvidia") != 0)
		return NOTIFY_DONE;
	if (action == MODULE_STATE_COMING) {
		rc = host_hooks_arm(hs);
		if (rc)
			/* The driver then reads all ones and gives the device up. */
			pr_err("vgpu_rs: host share: cannot hook the register functions of nvidia.ko (rc=%d)\n",
			       rc);
	} else if (action == MODULE_STATE_GOING) {
		host_hooks_disarm(hs);
	}
	return NOTIFY_DONE;
}

/* -------------------------------------------------------------------------
 * BAR0 scratch pages and the doorbells in them
 * ------------------------------------------------------------------------- */

static u64 host_pt_page(const struct vgpu_bar1_slot *bslot, u32 idx)
{
	return bslot->pt_small_pa + (u64)idx * 4096u;
}

/* PD0 entry (its PT_SMALL half) for 2 MiB block `k` of BAR0 */
u64 mdev_host_bar0_pde(const struct vgpu_bar1_slot *bslot, u32 k)
{
	BUILD_BUG_ON(HOST_USERMODE_OFF >> 21 != HOST_FAULT_OFF >> 21);
	return ((host_pt_page(bslot, k == 0u ? HOST_PT_ID
					: k == (HOST_USERMODE_OFF >> 21) ? HOST_PT_USERMODE
									 : HOST_PT_REST) >> 4) &
		0x000fffffffffff00ULL) | 0x02ULL;
}

static int host_put_page(struct vgpu_host_share *hs, const struct vgpu_bar1_slot *bslot,
			 u32 idx, void *buf)
{
	return vgpu_rs_phys_vram_rw(hs->d, host_pt_page(bslot, idx), buf, 4096, true);
}

/* Write a table that maps the pages of a 2 MiB block to HOST_PAGE_REST, but those at the
 * BAR0 offsets off[] to the pages page[]. */
static int host_put_pt(struct vgpu_host_share *hs, const struct vgpu_bar1_slot *bslot,
		       u32 idx, u64 *buf, const u32 *off, const u32 *page, u32 n)
{
	u32 i;

	for (i = 0; i < 512u + n; i++) {
		u32 pg = i < 512u ? HOST_PAGE_REST : page[i - 512u];

		buf[i < 512u ? i : (off[i - 512u] >> 12) & 511u] =
			((host_pt_page(bslot, pg) >> 4) & 0x000fffffffffff00ULL) | 0x09ULL;
	}
	return host_put_page(hs, bslot, idx, buf);
}

static int host_bar0_init(struct vgpu_host_share *hs)
{
	/* RM reads these past its register functions to see if the GPU is there. */
	static const u32 id_regs[] = { 0x0u, 0x4u, 0xa00u };
	static const u32 id_off[] = { 0u };
	static const u32 id_page[] = { HOST_PAGE_ID };
	static const u32 um_off[] = { HOST_USERMODE_OFF, HOST_FAULT_OFF };
	static const u32 um_page[] = { HOST_PAGE_USERMODE, HOST_PAGE_FAULT };
	struct vgpu_bar1_slot bslot;
	u64 *buf;
	int rc;
	u32 i;

	if (!mdev_bar1_slot_info(hs->d, hs->m->bar1_slot, &bslot))
		return -ENODEV;
	buf = kzalloc(4096, GFP_KERNEL);
	if (!buf)
		return -ENOMEM;
	rc = host_put_page(hs, &bslot, HOST_PAGE_FAULT, buf);
	for (i = 0; i < ARRAY_SIZE(id_regs); i++)
		mdev_bar0_read(hs->m, id_regs[i], (u8 *)buf + id_regs[i], 4);
	if (!rc)
		rc = host_put_page(hs, &bslot, HOST_PAGE_ID, buf);
	/* All ones is what a dead device returns: nobody mistakes it for a value. */
	memset(buf, 0xff, 4096);
	if (!rc)
		rc = host_put_page(hs, &bslot, HOST_PAGE_REST, buf);
	if (!rc)
		rc = host_put_page(hs, &bslot, HOST_PAGE_USERMODE, buf);
	if (!rc)
		rc = host_put_pt(hs, &bslot, HOST_PT_REST, buf, NULL, NULL, 0u);
	if (!rc)
		rc = host_put_pt(hs, &bslot, HOST_PT_ID, buf, id_off, id_page,
				 ARRAY_SIZE(id_off));
	if (!rc)
		rc = host_put_pt(hs, &bslot, HOST_PT_USERMODE, buf, um_off, um_page,
				 ARRAY_SIZE(um_off));
	kfree(buf);
	if (rc)
		return rc;

	rc = mdev_sync_bar1_hw(hs->m);
	if (rc)
		return rc;
	hs->usermode = ioremap(hs->bar_phys + HOST_BAR0_OFF + HOST_USERMODE_OFF, 4096);
	if (!hs->usermode)
		return -ENOMEM;
	writel(0x12345678u, hs->usermode + HOST_DB_REG);
	if (readl(hs->usermode + HOST_DB_REG) != 0x12345678u)
		return -EIO;
	writel(HOST_DB_IDLE, hs->usermode + HOST_DB_REG);
	return 0;
}

void mdev_host_kick_doorbell(struct vgpu_rs_mdev *m)
{
	atomic_set(&m->host->kick, 1);
}

static int host_poll_fn(void *data)
{
	struct vgpu_host_share *hs = data;
	struct vgpu_rs_mdev *m = hs->m;
	u64 last = 0ULL;

	current->timer_slack_ns = 1000;
	while (!kthread_should_stop()) {
		bool hit = atomic_xchg(&hs->kick, 0) != 0;
		u64 now = ktime_get_ns();

		/* After a revoke the page is not there until the next sync. */
		if (mdev_bar1_is_synced(m)) {
			u32 tok = readl(hs->usermode + HOST_DB_REG);
			u32 t = 0u;

			if (tok != HOST_DB_IDLE && (tok >> 16) != 0xbad0u) {
				writel(HOST_DB_IDLE, hs->usermode + HOST_DB_REG);
				(void)readl(hs->usermode + HOST_DB_REG);
				mdev_ring_doorbell(m, tok);
				hit = true;
			}
			mdev_bar0_read(m, HOST_USERMODE_OFF + HOST_TIME1_REG, &t, 4);
			writel(t, hs->usermode + HOST_TIME1_REG);
			mdev_bar0_read(m, HOST_USERMODE_OFF + HOST_TIME0_REG, &t, 4);
			writel(t, hs->usermode + HOST_TIME0_REG);
		}
		if (hit) {
			/* The page holds one token: a second doorbell overwrites the first.
			 * Both wrote GP_PUT before, so that tells who rang. */
			u32 toks[32];
			u32 i, n = mdev_advanced_tokens(m, toks, ARRAY_SIZE(toks));

			for (i = 0; i < n; i++)
				mdev_ring_doorbell(m, toks[i]);
			if (n == ARRAY_SIZE(toks))
				atomic_set(&hs->kick, 1);
			last = now;
			cond_resched();
			continue;
		}
		if (now - last < 2u * NSEC_PER_MSEC)
			usleep_range(10, 20);
		else if (READ_ONCE(m->chan_hi_water) && now - last < NSEC_PER_SEC)
			usleep_range(80, 120);
		else
			usleep_range(500, 1000);
	}
	return 0;
}

/* -------------------------------------------------------------------------
 * Lifecycle
 * ------------------------------------------------------------------------- */

int vgpu_rs_host_check_params(struct vgpu_rs_dev *d)
{
	if (!host_vram_mb)
		return 0;
	if (dev_is_zero_fb(d) || dev_is_v3(d)) {
		pr_err("vgpu_rs: host_vram_mb is supported only on Turing, Ampere and Ada GPUs\n");
		return -EOPNOTSUPP;
	}
	if (host_vram_mb < 1024u || (host_vram_mb & 1u)) {
		pr_err("vgpu_rs: host_vram_mb=%u is not an even size of at least 1024\n",
		       host_vram_mb);
		return -EINVAL;
	}
	return 0;
}

static void host_free(struct vgpu_host_share *hs)
{
	struct host_dma_map *n, *tmp;
	struct interval_tree_node *it;

	/* Unbinds the driver, so nothing of it runs afterwards. */
	host_pci_destroy(hs);
	if (hs->mod_nb_on)
		unregister_module_notifier(&hs->mod_nb);
	host_hooks_disarm(hs);
	WRITE_ONCE(g_host, NULL);
	if (hs->bus_nb_on)
		bus_unregister_notifier(&pci_bus_type, &hs->bus_nb);
	host_msi_destroy(hs);
	if (hs->poll)
		kthread_stop(hs->poll);
	if (hs->m) {
		cancel_delayed_work_sync(&hs->unmap_work);
		if (atomic_read(&hs->m->open_count) > 0)
			mdev_client_close(hs->m);
		irq_work_sync(&hs->irq_work);
		if (hs->usermode)
			iounmap(hs->usermode);
		mdev_client_destroy(hs->m);
	}
	list_for_each_entry_safe(n, tmp, &hs->unmap_pending, lnode)
		kfree(n);
	while ((it = interval_tree_iter_first(&hs->maps, 0, ULONG_MAX))) {
		interval_tree_remove(it, &hs->maps);
		kfree(container_of(it, struct host_dma_map, it));
	}
	kfree(hs);
}

int vgpu_rs_host_start(struct vgpu_rs_dev *d)
{
	struct vgpu_host_share *hs;
	struct vgpu_rs_mdev *m;
	const char *what;
	int rc, dom;

	if (!host_vram_mb)
		return 0;
	if (!d->bar1_hw_ready || !d->bar1_rebar_mode) {
		pr_err("vgpu_rs: host share needs resizable BAR (BAR1 of at least 4 GiB)\n");
		return -EOPNOTSUPP;
	}
	hs = kzalloc(sizeof(*hs), GFP_KERNEL);
	if (!hs)
		return -ENOMEM;
	hs->d = d;
	spin_lock_init(&hs->map_lock);
	hs->maps = RB_ROOT_CACHED;
	INIT_LIST_HEAD(&hs->unmap_pending);
	init_waitqueue_head(&hs->inval_wq);
	INIT_DELAYED_WORK(&hs->unmap_work, host_unmap_work_fn);
	init_irq_work(&hs->irq_work, host_irq_work_fn);
	mutex_init(&hs->probe_lock);
	for (dom = HOST_PCI_DOMAIN_BASE; dom < 0xffff && pci_find_bus(dom, 0); dom++)
		;
	hs->sysdata.domain = dom;
	hs->sysdata.node = dev_to_node(&d->pdev->dev);

	what = "client";
	m = mdev_client_create(d, &d->pdev->dev, (u64)host_vram_mb << 20, hs);
	if (IS_ERR(m)) {
		rc = PTR_ERR(m);
		goto err;
	}
	hs->m = m;
	if (m->bar1_slot >= d->bar1_max_slots) {
		what = "BAR1 slot";
		rc = -ENOSPC;
		goto err;
	}
	hs->bar_phys = d->bar1_phys_base + m->bar1_hw_off;
	rc = mdev_client_open(m);
	if (rc)
		goto err;

	what = "BAR0 pages";
	rc = host_bar0_init(hs);
	if (rc)
		goto err;

	what = "doorbell thread";
	hs->poll = kthread_run(host_poll_fn, hs, "vgpu_rs_host");
	if (IS_ERR(hs->poll)) {
		rc = PTR_ERR(hs->poll);
		hs->poll = NULL;
		goto err;
	}

	what = "register hooks";
	WRITE_ONCE(g_host, hs);
	hs->mod_nb.notifier_call = host_mod_notify;
	rc = register_module_notifier(&hs->mod_nb);
	if (rc)
		goto err;
	hs->mod_nb_on = true;
	/* -ENOENT: nvidia.ko is not loaded yet. */
	rc = host_hooks_arm(hs);
	if (rc && rc != -ENOENT)
		goto err;

	what = "MSI domain";
	rc = host_msi_create(hs);
	if (rc)
		goto err;

	what = "PCI device";
	hs->bus_nb.notifier_call = host_bus_notify;
	rc = bus_register_notifier(&pci_bus_type, &hs->bus_nb);
	if (rc)
		goto err;
	hs->bus_nb_on = true;
	rc = host_pci_create(hs);
	if (rc)
		goto err;
	pci_bus_add_devices(hs->bridge->bus);
	pr_info("vgpu_rs[vm%u]: host share is PCI device %s with %u MiB VRAM\n",
		m->vm_id, pci_name(hs->vpdev), host_vram_mb);
	return 0;

err:
	pr_err("vgpu_rs: host share: %s failed (rc=%d), continuing without it\n", what, rc);
	host_free(hs);
	return rc;
}

/* The caller has excluded a concurrent start: both run from module load and unload. */
void vgpu_rs_host_stop(void)
{
	struct vgpu_host_share *hs = g_host;

	if (hs)
		host_free(hs);
}

#else

int vgpu_rs_host_check_params(struct vgpu_rs_dev *d)
{
	if (!host_vram_mb)
		return 0;
	pr_err("vgpu_rs: host_vram_mb needs an x86_64 kernel 6.18 or later with KPROBES, IRQ_MSI_LIB and PREEMPT_COUNT\n");
	return -EOPNOTSUPP;
}

int vgpu_rs_host_start(struct vgpu_rs_dev *d)
{
	return 0;
}

void vgpu_rs_host_stop(void)
{
}

void mdev_host_inject_irq(struct vgpu_rs_mdev *m)
{
}

void mdev_host_kick_doorbell(struct vgpu_rs_mdev *m)
{
}

bool mdev_host_one_mapping(struct vgpu_rs_mdev *m, u64 pa, u64 len)
{
	return false;
}

int mdev_host_mem_pin(struct vgpu_rs_mdev *m, u64 pa, int npage, struct page **pages)
{
	return -EOPNOTSUPP;
}

void mdev_host_mem_unpin(struct vgpu_rs_mdev *m, u64 pa, int npage)
{
}

int mdev_host_mem_rw(struct vgpu_rs_mdev *m, u64 pa, void *buf, size_t len, bool write)
{
	return -EOPNOTSUPP;
}

u64 mdev_host_bar0_pde(const struct vgpu_bar1_slot *bslot, u32 k)
{
	return 0ULL;
}

#endif
