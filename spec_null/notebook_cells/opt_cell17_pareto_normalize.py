import optuna
import plotly.graph_objects as go
import numpy as np
import torch
from optuna.trial import TrialState

db_file_path = 'sqlite:///optuna_study.db'
summaries = optuna.get_all_study_summaries(storage=db_file_path)
last_study_name = summaries[-1].study_name
study = optuna.load_study(study_name=last_study_name, storage=db_file_path)


# ==========================================
# 1. Ideal & Nadir — כולל Vouras
# ==========================================
all_complete_trials = [
    t for t in study.trials 
    if t.state == TrialState.COMPLETE
]
all_values = np.array([t.values for t in all_complete_trials])

# חישוב Vouras לפני הנרמול
vouras_spectral = torch.matmul(steering_matrix, s_lin)
vouras_null_energy_lin = torch.sum(torch.abs(vouras_spectral)**2).item()
vouras_null_db = 10 * np.log10(vouras_null_energy_lin + 1e-20)

_, vouras_pslr_tensor, vouras_islr_tensor = calculate_mf_pslr_islr_torch(s_lin, db=True)
vouras_pslr_db = vouras_pslr_tensor.item()
vouras_islr_db = vouras_islr_tensor.item()
vouras_raw = np.array([vouras_null_db, vouras_pslr_db, vouras_islr_db])

# ✅ מחשבים ideal/nadir על כלל הערכים כולל Vouras
all_values_with_vouras = np.vstack([all_values, vouras_raw])

ideal = all_values_with_vouras.min(axis=0)
nadir = all_values_with_vouras.max(axis=0)

print(f"Ideal Point: Nulls={ideal[0]:.2f}, PSLR={ideal[1]:.2f}, ISLR={ideal[2]:.2f}")
print(f"Nadir Point: Nulls={nadir[0]:.2f}, PSLR={nadir[1]:.2f}, ISLR={nadir[2]:.2f}")
print(f"Vouras Raw:  Nulls={vouras_raw[0]:.2f}, PSLR={vouras_raw[1]:.2f}, ISLR={vouras_raw[2]:.2f}")

def normalize(values, ideal, nadir):
    denom = nadir - ideal
    denom = np.where(denom == 0, 1e-10, denom)
    return (values - ideal) / denom

# עכשיו Vouras מובטח להיות בתוך [0,1]
vouras_norm = normalize(vouras_raw, ideal, nadir)
print(f"Vouras Norm: Nulls={vouras_norm[0]:.3f}, PSLR={vouras_norm[1]:.3f}, ISLR={vouras_norm[2]:.3f}")


# ==========================================
# 3. הפרדה לקבוצות — param_names לפני הלולאה
# ==========================================
best_trial_numbers = {t.number for t in study.best_trials}

# שולפים param_names מהניסוי הראשון שהושלם
param_names = sorted(all_complete_trials[0].params.keys())

pareto_data   = {"x": [], "y": [], "z": [], "custom": []}
dominated_data = {"x": [], "y": [], "z": [], "custom": []}

for t in all_complete_trials:
    norm = normalize(np.array(t.values), ideal, nadir)
    hover_info = [
        t.number,
        t.values[0],
        t.values[1],
        t.values[2],
        *[t.params.get(k, float('nan')) for k in param_names]
    ]
    target = pareto_data if t.number in best_trial_numbers else dominated_data
    target["x"].append(norm[0])
    target["y"].append(norm[1])
    target["z"].append(norm[2])
    target["custom"].append(hover_info)

print(f"Pareto Front (Non-Dominated): {len(pareto_data['x'])} trials")
print(f"Dominated:                    {len(dominated_data['x'])} trials")
''' 
# ==========================================
# 4. Hover template
# ==========================================
def build_hovertemplate(param_names):
    template = (
        "<b>Trial #%{customdata[0]}</b><br>"
        "─────────────────────<br>"
        "<b>Objectives (Raw):</b><br>"
        "  Null Energy: %{customdata[1]:.3f} dB<br>"
        "  PSLR:        %{customdata[2]:.3f} dB<br>"
        "  ISLR:        %{customdata[3]:.3f} dB<br>"
        "─────────────────────<br>"
        "<b>Parameters:</b><br>"
    )
    for idx, name in enumerate(param_names):
        template += f"  {name}: %{{customdata[{idx + 4}]:.4f}}<br>"
    template += "<extra></extra>"
    return template

hover_template = build_hovertemplate(param_names)

# ==========================================
# 5. גרף 3D
# ==========================================
fig_3d = go.Figure()

fig_3d.add_trace(go.Scatter3d(
    x=dominated_data["x"], y=dominated_data["y"], z=dominated_data["z"],
    customdata=dominated_data["custom"],
    hovertemplate=hover_template,
    mode='markers',
    marker=dict(color='red', size=4, opacity=0.5,
                line=dict(width=0.5, color='darkred')),
    name='Dominated Trials',
))

fig_3d.add_trace(go.Scatter3d(
    x=pareto_data["x"], y=pareto_data["y"], z=pareto_data["z"],
    customdata=pareto_data["custom"],
    hovertemplate=hover_template,
    mode='markers',
    marker=dict(color='blue', size=6, opacity=0.9,
                line=dict(width=1, color='darkblue')),
    name='Pareto Front (Non-Dominated)',
))

fig_3d.add_trace(go.Scatter3d(
    x=[vouras_norm[0]], y=[vouras_norm[1]], z=[vouras_norm[2]],
    mode='markers+text',
    marker=dict(color='yellow', size=10, symbol='diamond',
                line=dict(width=2, color='black')),
    text=['Vouras'], textposition='top center',
    name='Vouras (Benchmark)',
    hovertemplate=(
        "<b>Vouras (Benchmark)</b><br>"
        "─────────────────────<br>"
        f"Null Energy: {vouras_null_db:.3f} dB<br>"
        f"PSLR:        {vouras_pslr_db:.3f} dB<br>"
        f"ISLR:        {vouras_islr_db:.3f} dB<br>"
        "<extra></extra>"
    )
))

fig_3d.update_layout(
    title="3D Pareto Front (Min-Max Normalized) vs Vouras Benchmark",
    scene=dict(
        aspectmode='cube',
        xaxis=dict(range=[0, 1], title="Null Energy (0=Best)"),
        yaxis=dict(range=[0, 1], title="PSLR (0=Best)"),
        zaxis=dict(range=[0, 1], title="ISLR (0=Best)")
    ),
    legend=dict(x=0.8, y=0.9, itemclick='toggle', itemdoubleclick='toggleothers')
)
fig_3d.show()

# ==========================================
# 6. חיתוכים 2D — גם ידניים לעקביות
# ==========================================
pairs = [
    (0, 1, "Null Energy (Norm)", "PSLR (Norm)"),
    (0, 2, "Null Energy (Norm)", "ISLR (Norm)"),
    (1, 2, "PSLR (Norm)",        "ISLR (Norm)"),
]

for i, j, xlabel, ylabel in pairs:
    fig_2d = go.Figure()

    fig_2d.add_trace(go.Scatter(
        x=dominated_data["x"] if i == 0 else (dominated_data["y"] if i == 1 else dominated_data["z"]),
        y=dominated_data["y"] if j == 1 else dominated_data["z"],
        customdata=dominated_data["custom"],
        hovertemplate=hover_template,
        mode='markers',
        marker=dict(color='red', size=6, opacity=0.5),
        name='Dominated Trials',
    ))

    fig_2d.add_trace(go.Scatter(
        x=pareto_data["x"] if i == 0 else (pareto_data["y"] if i == 1 else pareto_data["z"]),
        y=pareto_data["y"] if j == 1 else pareto_data["z"],
        customdata=pareto_data["custom"],
        hovertemplate=hover_template,
        mode='markers',
        marker=dict(color='blue', size=8, opacity=0.9),
        name='Pareto Front (Non-Dominated)',
    ))

    fig_2d.add_trace(go.Scatter(
        x=[vouras_norm[i]], y=[vouras_norm[j]],
        mode='markers+text',
        marker=dict(color='yellow', size=14, symbol='diamond',
                    line=dict(width=2, color='black')),
        text=['Vouras'], textposition='top right',
        name='Vouras (Benchmark)',
        hovertemplate=(
            "<b>Vouras (Benchmark)</b><br>"
            f"Null Energy: {vouras_null_db:.3f} dB<br>"
            f"PSLR:        {vouras_pslr_db:.3f} dB<br>"
            f"ISLR:        {vouras_islr_db:.3f} dB<br>"
            "<extra></extra>"
        )
    ))

    fig_2d.update_layout(
        title=f"2D Pareto Front: {xlabel} vs {ylabel}",
        xaxis=dict(range=[-0.05, 1.1], title=xlabel),
        yaxis=dict(range=[-0.05, 1.1], title=ylabel),
        legend=dict(itemclick='toggle', itemdoubleclick='toggleothers')
    )
    fig_2d.show()

'''

import optuna
import numpy as np
import torch
from optuna.trial import TrialState
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ==========================================
# 0. הגדרות IEEE (Matplotlib)
# ==========================================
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
        'lines.linewidth': 0.6,      
        'axes.linewidth': 0.6,       
        'grid.linewidth': 0.5,       
        'lines.markersize': 3,       
        'figure.figsize': (3.5, 2.6) # Single column width for IEEE
    })

configure_ieee_style()


# ==========================================
# 5. גרף 3D (Matplotlib)
# ==========================================
fig_3d = plt.figure()
ax_3d = fig_3d.add_subplot(111, projection='3d')

# Dominated
ax_3d.scatter(dominated_data["x"], dominated_data["y"], dominated_data["z"],
              c='red', s=4, alpha=0.4, edgecolors='none', label='Dominated')

# Pareto
ax_3d.scatter(pareto_data["x"], pareto_data["y"], pareto_data["z"],
              c='blue', s=6, alpha=0.9, edgecolors='none', label='Pareto Front')

# Vouras
ax_3d.scatter([vouras_norm[0]], [vouras_norm[1]], [vouras_norm[2]],
              c='yellow', marker='D', s=20, edgecolors='black', linewidth=0.5, label='Vouras', zorder=10)

# טקסט ליד Vouras ב-3D
ax_3d.text(vouras_norm[0], vouras_norm[1], vouras_norm[2] + 0.05, "Vouras", 
           fontsize=7, ha='center', zorder=11)

# עיצוב הצירים
ax_3d.set_xlabel("Null Energy (Norm)")
ax_3d.set_ylabel("PSLR (Norm)")
ax_3d.set_zlabel("ISLR (Norm)")

ax_3d.set_xlim([0, 1])
ax_3d.set_ylim([0, 1])
ax_3d.set_zlim([0, 1])

# זווית צפייה (אפשר לשחק עם המספרים כדי לסובב את הגרף)
ax_3d.view_init(elev=20, azim=45)

# מקרא
ax_3d.legend(loc='upper right', bbox_to_anchor=(1.1, 1.1))

# שמירה לתמונה
plt.tight_layout()
plt.savefig('pareto_3d_ieee.png', format='png', bbox_inches='tight')
# המלצה: עבור מאמרים עדיף לשמור גם כוקטור
plt.savefig('pareto_3d_ieee.pdf', format='pdf', bbox_inches='tight')
plt.show()

# ==========================================
# 6. חיתוכים 2D (Matplotlib)
# ==========================================
pairs = [
    (0, 1, "Null Energy (Norm)", "PSLR (Norm)"),
    (0, 2, "Null Energy (Norm)", "ISLR (Norm)"),
    (1, 2, "PSLR (Norm)",        "ISLR (Norm)"),
]

for idx, (i, j, xlabel, ylabel) in enumerate(pairs):
    fig_2d, ax_2d = plt.subplots()

    # שליפת המידע הנכון לציר ה-X ולציר ה-Y
    def get_axis_data(data_dict, axis_idx):
        if axis_idx == 0: return data_dict["x"]
        if axis_idx == 1: return data_dict["y"]
        if axis_idx == 2: return data_dict["z"]

    dom_x = get_axis_data(dominated_data, i)
    dom_y = get_axis_data(dominated_data, j)
    par_x = get_axis_data(pareto_data, i)
    par_y = get_axis_data(pareto_data, j)

    # Dominated
    ax_2d.scatter(dom_x, dom_y, c='red', s=4, alpha=0.4, edgecolors='none', label='Dominated')
    
    # Pareto
    ax_2d.scatter(par_x, par_y, c='blue', s=6, alpha=0.9, edgecolors='none', label='Pareto Front')
    
    # Vouras
    ax_2d.scatter([vouras_norm[i]], [vouras_norm[j]], c='yellow', marker='D', s=25, 
                  edgecolors='black', linewidth=0.5, label='Vouras', zorder=10)
    
    # טקסט ליד Vouras ב-2D
    ax_2d.annotate("Vouras", (vouras_norm[i], vouras_norm[j]), 
                   xytext=(5, 5), textcoords='offset points', fontsize=7)

    # עיצוב
    ax_2d.set_xlabel(xlabel)
    ax_2d.set_ylabel(ylabel)
    ax_2d.set_xlim([-0.05, 1.05])
    ax_2d.set_ylim([-0.05, 1.05])
    ax_2d.grid(True, linestyle='--', alpha=0.6)
    
    # מקרא
    ax_2d.legend(loc='best')

    # שמירה
    plt.tight_layout()
    filename_png = f'pareto_2d_{i}_vs_{j}_ieee.png'
    filename_pdf = f'pareto_2d_{i}_vs_{j}_ieee.pdf'
    
    plt.savefig(filename_png, format='png', bbox_inches='tight')
    plt.savefig(filename_pdf, format='pdf', bbox_inches='tight')
    
    plt.show()