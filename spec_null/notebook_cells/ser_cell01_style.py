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
        'legend.fontsize': 8,
        'figure.dpi': 600,      # Required for Line Art by IEEE
        'savefig.dpi': 600,     
        'lines.linewidth': 1.5,
        'lines.markersize': 4,
        'figure.figsize': (3.5, 2.6)
    })

configure_ieee_style()