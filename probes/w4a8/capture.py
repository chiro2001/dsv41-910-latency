"""Add ordered IDs to the existing single-DIE audit. No timing from this run."""
import routeaudit as audit

def install():
    audit.install()
    old = audit.report
    def report(r):
        rows = {"target": [], "draft": []}
        for m, shape in audit._all:
            step, ids = m._lx_ids
            n = int(step[0])
            if n:
                start = max(0, n-audit.CAP)
                ordered = ids.cpu()[(list(i % audit.CAP for i in range(start, n)))]
                rows['target' if shape[0] == 6 else 'draft'].append(ordered.tolist())
        res = old(r)
        for tag, group in res.items():
            for data, ids in zip(group, rows[tag], strict=True):
                data["ids"] = ids
        return res
    audit.report = report
