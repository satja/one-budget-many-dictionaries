"""Draw the learned source tree and dictionary assignments for Online Boutique."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from dtesrc.paths import REPO_ROOT, RESULTS

# Short message fragments from the RCAEval RE3-OB mining block, with identifiers omitted.
# Dataset DOI 10.5281/zenodo.14590730, CC BY 4.0. See the paper's RCAEval citation.
MESSAGES = {
    "cartservice": "GetCartAsync called",
    "checkoutservice": "[PlaceOrder] user_id=",
    "currencyservice": "conversion request successful",
    "adservice": "received ad request",
    "shippingservice": "[GetQuote] received request",
    "emailservice": "send order confirmation email",
    "frontend": "request started",
    "redis": "Background saving started",
    "paymentservice": "PaymentService#Charge invoked",
    "recommendationservice": "product_ids=[",
}
RUN = "2026-11-30-v3-rcaeval-re3-logs-s1"


def main():
    plt.rcParams["pdf.fonttype"] = 42
    run = json.loads((RESULTS / RUN / "record.json").read_bytes())
    point, = [r for r in run["results"] if r["budget"] == 32 * 1024]
    names = [unit["name"] for unit in run["units"]]
    children = dict(enumerate(run["tree_merges"], start=len(names)))
    leaves = {i: [name] for i, name in enumerate(names)}
    for parent, (left, right) in children.items():
        # Rotate branches so the larger subtree appears first.
        if len(leaves[right]) > len(leaves[left]):
            left, right = right, left
            children[parent] = left, right
        leaves[parent] = leaves[left] + leaves[right]
    order = leaves[max(children)]
    frontier = dict(zip(point["frontier_nodes"], point["groups"]))
    if (set(order) != set(MESSAGES) or len(frontier) != point["n_dictionaries"]
            or sorted(s for v in frontier for s in leaves[v]) != sorted(names)
            or sum(g["dict_size"] for g in frontier.values()) != point["budget"]):
        raise ValueError("unexpected Online Boutique allocation")

    blue, rust, ink = "#135D77", "#A24A16", "#23333E"
    fig = plt.figure(figsize=(7, 2.12))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 504), ylim=(0, 153))
    ax.axis("off")

    def label(x, y, text, **kw):
        ax.text(x, y, text, va="center", fontsize=8, **kw)

    for x, title in [(2, "Similarity tree"), (86, "Service"), (165, "Message excerpt"),
                     (323, "Dict. ID"), (371, "Allocation (KiB)")]:
        label(x, 145, title, weight="bold", color=ink)
    ax.plot([2, 502], [137, 137], lw=.6, color=ink)
    rows = {name: 128 - 13.2*i for i, name in enumerate(order)}
    pos = {i: (76, rows[name]) for i, name in enumerate(names)}
    for parent, (left, right) in children.items():
        x1, y1 = pos[left]
        x2, y2 = pos[right]
        x = min(x1, x2) - 9
        pos[parent] = (x, (y1+y2)/2)
        ax.plot([x1, x, x, x2], [y1, y1, y2, y2], color=rust if parent in frontier else "#657986",
                lw=1.2 if parent in frontier else .85, solid_capstyle="round")

    for node, group in frontier.items():
        members = leaves[node]
        if set(members) != set(group["members"]):
            raise ValueError("frontier and assigned sources disagree")
        shared = len(members) > 1
        color = rust if shared else blue
        x, y = pos[node]
        ax.plot(x, y, "o", ms=5, color=color, zorder=4)
        top, bottom = rows[members[0]], rows[members[-1]]
        if shared:
            ax.add_patch(Rectangle((81, bottom-6), 421, top-bottom+12, fc="#FDF2E9", zorder=-1))
            ax.plot([309, 314, 314, 309], [top, top, bottom, bottom], color=color, lw=.9)
        ax.plot([314 if shared else 309, 320], [y, y], color=color, lw=.9)
        for name in members:
            service = name.replace("service", "")
            label(86, rows[name], service, color=color, weight="bold" if shared else "normal")
            label(165, rows[name], MESSAGES[name], family="monospace", color=ink)
        label(339, y, str(group["dictionary"]["dict_id"]), ha="center", color=color)
        size = group["dict_size"] // 1024
        ax.barh(y, 6.7*size, left=371, height=7, color=color)
        label(375 + 6.7*size, y, str(size), color=ink)

    fig.savefig(REPO_ROOT / "paper/figures/routing.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
