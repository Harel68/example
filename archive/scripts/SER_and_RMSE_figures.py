import matplotlib.pyplot as plt
import pandas as pd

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

# =========================================================
# 1. שרטוט גרף ה-SER
# =========================================================
snr = [0, 2, 4, 6, 8, 10, 12, 14]

prop_1259 = [0.291881944, 0.195895833, 0.110777778, 0.045395833, 0.011993056, 0.001675, 7.38e-05, 7.29e-07]
prop_871 = [0.293993056, 0.199763889, 0.116048611, 0.050208333, 0.015555556, 0.002941667, 0.000280365, 1.16e-05]
vouras = [0.313, 0.232840278, 0.154972222, 0.097152778, 0.05675, 0.033691667, 0.021016667, 0.0133375]
theoretical = [0.292139018, 0.197235317, 0.109798884, 0.045484949, 0.01197272, 0.00156479, 6.86e-05, 5.39e-07]

plt.figure()

plt.semilogy(snr, theoretical, marker='', linestyle='-', color='blue', label='SER_Theoretical') 
plt.semilogy(snr, vouras, marker='s', linestyle='--', color='black', label='Vouras')     
plt.semilogy(snr, prop_1259, marker='o', color='green', label='Proposed_Method_1259') 
plt.semilogy(snr, prop_871, marker='^', color='red', label='Proposed_Method_871')  

plt.xlabel('SNR (dB)')
plt.ylabel('SER')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig('SER_finale.png')
plt.show()

# =========================================================
# 2. שרטוט גרף ה-RMSE מתוך קובץ האקסל
# =========================================================
# קריאת הנתונים מהקובץ (אם הקובץ הוא xlsx רגיל, אפשר למחוק את engine='pyxlsb')
df = pd.read_excel('RMSE_all.xlsb', engine='pyxlsb')

# חילוץ העמודות לפי הסדר שביקשת
snr_rmse = df.iloc[:, 0]
chirp = df.iloc[:, 1]
prop_871_rmse = df.iloc[:, 2]
prop_1259_rmse = df.iloc[:, 3]
vouras_rmse = df.iloc[:, 4]

plt.figure()

# שרטוט הנתונים (ה-Chirp מוצג כקו חלק בדומה ל-Theoretical, ושאר השיטות עם הסמנים התואמים ל-SER)
plt.semilogy(snr_rmse, chirp, marker='', linestyle='-', color='blue', label='Chirp')
plt.semilogy(snr_rmse, vouras_rmse, marker='s', linestyle='--', color='black', markevery=15, label='Vouras')
plt.semilogy(snr_rmse, prop_1259_rmse, marker='o', color='green', markevery=15, label='Proposed_Method_1259')
plt.semilogy(snr_rmse, prop_871_rmse, marker='^', color='red', markevery=15, label='Proposed_Method_871')

plt.xlabel('SNR (dB)')
plt.ylabel('RMSE')
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plt.savefig('RMSE_finale.png')
plt.show()