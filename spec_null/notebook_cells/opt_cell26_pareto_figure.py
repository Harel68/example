# ==========================================
# 7. תמונה משולבת: 3D + שלושת חיתוכי ה-2D בתמונה אחת
#    חזית פרטו בלבד (בלי Dominated), בלי כותרות, (a)-(d) מתחת לכל גרף
#    הדגשה: Trial 871 (אדום), Trial 1259 (ירוק)
#    להריץ אחרי התא הקודם (משתמש ב-pareto_data, vouras_norm,
#    normalize, ideal, nadir, all_complete_trials)
# ==========================================
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def configure_ieee_style():
    """Configures matplotlib for IEEE publication standards."""
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.labelsize': 10,
        'axes.titlesize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 6,
        'figure.dpi': 600,
        'savefig.dpi': 600,

        # --- העובי החדש והמעודן ---
        'lines.linewidth': 0.6,
        'axes.linewidth': 0.6,
        'grid.linewidth': 0.5,
        'lines.markersize': 3,
        # ---------------------------

        'figure.figsize': (3.5, 2.6)
    })

configure_ieee_style()

# ---- הניסויים להדגשה: מספר ניסוי -> צבע ----
highlight = {871: 'red', 1259: 'green'}

trials_by_number = {t.number: t for t in all_complete_trials}
hl_norm = {}
for n in highlight:
    if n not in trials_by_number:
        print(f"Warning: Trial {n} not found among COMPLETE trials - skipped")
        continue
    hl_norm[n] = normalize(np.array(trials_by_number[n].values), ideal, nadir)

PAR_C = 'tab:blue'
ANN_FS = plt.rcParams['xtick.labelsize']   # גודל טקסט לתוויות הנקודות
MS = plt.rcParams['lines.markersize']      # 3 -> בסיס לגדלי הסמנים

def get_axis_data(data_dict, axis_idx):
    return np.asarray(data_dict["xyz"[axis_idx]])

# ---- פיגורה 2x2: כל פאנל בגודל הפורמט (3.5x2.6) ----
w, h = plt.rcParams['figure.figsize']
fig = plt.figure(figsize=(2 * w, 2 * h))
gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.32)

# ---------- (a) 3D ----------
ax3 = fig.add_subplot(gs[0, 0], projection='3d', computed_zorder=False)
ax3.scatter(pareto_data["x"], pareto_data["y"], pareto_data["z"],
            c=PAR_C, s=(MS * 1.2) ** 2, alpha=0.9, edgecolors='none')
ax3.scatter([vouras_norm[0]], [vouras_norm[1]], [vouras_norm[2]],
            c='yellow', marker='D', s=(MS * 1.6) ** 2, edgecolors='black',
            linewidths=0.5, depthshade=False, zorder=10)
for n, v in hl_norm.items():
    ax3.scatter([v[0]], [v[1]], [v[2]], c=highlight[n], marker='*', s=(MS * 3.5) ** 2,
                edgecolors='black', linewidths=0.4, depthshade=False, zorder=12)
    ax3.text(v[0], v[1], v[2] + 0.08, f"#{n}", color=highlight[n],
             fontsize=ANN_FS, fontweight='bold', ha='center', zorder=13)
ax3.set_xlabel("Null Energy", labelpad=-2)
ax3.set_ylabel("PSLR", labelpad=-2)
ax3.set_zlabel("ISLR", labelpad=-3)
ax3.set_xlim([0, 1]); ax3.set_ylim([0, 1]); ax3.set_zlim([0, 1])
ax3.set_xticks([0, 0.5, 1]); ax3.set_yticks([0, 0.5, 1]); ax3.set_zticks([0, 0.5, 1])
ax3.tick_params(pad=-2)
ax3.view_init(elev=20, azim=45)

# ---------- (b)-(d) 2D ----------
pairs = [
    (0, 1, "Null Energy", "PSLR", gs[0, 1]),
    (0, 2, "Null Energy", "ISLR", gs[1, 0]),
    (1, 2, "PSLR",        "ISLR", gs[1, 1]),
]
axes = [ax3]
for i, j, xlabel, ylabel, cell in pairs:
    ax = fig.add_subplot(cell)
    ax.scatter(get_axis_data(pareto_data, i), get_axis_data(pareto_data, j),
               c=PAR_C, s=(MS * 1.2) ** 2, alpha=0.9, edgecolors='none')
    ax.scatter([vouras_norm[i]], [vouras_norm[j]], c='yellow', marker='D',
               s=(MS * 1.8) ** 2, edgecolors='black', linewidths=0.5, zorder=10)
    ax.annotate("Vouras", (vouras_norm[i], vouras_norm[j]), xytext=(-4, 5),
                textcoords='offset points', fontsize=ANN_FS, ha='right')
    for n, v in hl_norm.items():
        ax.scatter([v[i]], [v[j]], c=highlight[n], marker='*', s=(MS * 3.5) ** 2,
                   edgecolors='black', linewidths=0.4, zorder=12)
        ax.annotate(f"#{n}", (v[i], v[j]), xytext=(6, 4), textcoords='offset points',
                    fontsize=ANN_FS, fontweight='bold', color=highlight[n], zorder=13)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_xlim([-0.05, 1.05]); ax.set_ylim([-0.05, 1.05])
    ax.grid(True, linestyle='--', alpha=0.6)
    axes.append(ax)

# ---- (a)-(d) מתחת לכל גרף (מתחת לתווית ציר ה-X) ----
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
inv = fig.transFigure.inverted()
for ax, tag in zip(axes, "abcd"):
    pos = ax.get_position()
    bottom = ax.get_tightbbox(renderer).transformed(inv).y0
    fig.text((pos.x0 + pos.x1) / 2, bottom - 0.008, f"({tag})", ha='center', va='top')

# ---- מקרא משותף בתחתית ----
handles = [
    Line2D([], [], ls='', marker='o', color=PAR_C, ms=MS, label='Pareto Front'),
    Line2D([], [], ls='', marker='D', mfc='yellow', mec='black', ms=MS * 1.3, label='Vouras'),
] + [
    Line2D([], [], ls='', marker='*', mfc=c, mec='black', mew=0.4, ms=MS * 2.5, label=f'Trial {n}')
    for n, c in highlight.items() if n in hl_norm
]
fig.legend(handles=handles, loc='upper center', ncol=len(handles), frameon=False,
           bbox_to_anchor=(0.5, axes[2].get_tightbbox(renderer).transformed(inv).y0 - 0.04))

# ---- שמירה כתמונה אחת ----
plt.savefig('pareto_combined_ieee.png', format='png', bbox_inches='tight')
plt.savefig('pareto_combined_ieee.pdf', format='pdf', bbox_inches='tight')
plt.show()