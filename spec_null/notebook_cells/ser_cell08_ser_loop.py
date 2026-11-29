np.random.seed(42)
import csv

from scipy.special import erf

def Q(x):
    return 0.5-0.5*erf(x/np.sqrt(2))

SNR = [0, 2, 4, 6, 8, 10, 12, 14]
StC_ratio = [5] # Sensing to Communication ratio
sigma = []


# M[h, w] = M[StC, SNR]
W, H = len(SNR), len(StC_ratio)

SER_ISAC = [[0 for x in range(W)] for y in range(H)] 
SER_OFDM = [[0 for x in range(W)] for y in range(H)]
SER_VOURAS = [[0 for x in range(W)] for y in range(H)]
SER_QAM = [[0 for x in range(W)] for y in range(H)]

iteration = 3e3
iteration_i = iteration

for i, r in enumerate(StC_ratio):

    alpha = r**2/(1+r**2)
    sensing_signal_isac = np.sqrt(alpha) * s_nulled
    sensing_signal_vouras = np.sqrt(alpha)* s_lin
    
    for v, SNR_val in enumerate(SNR):
        equal_num_isac = 0
        equal_num_ofdm = 0
        equal_num_vouras = 0

        if SNR_val == 10:
            iteration = 5e3
            iteration_i = iteration
        if SNR_val > 10:
            iteration_i = 4e5
        SER_val_isac = SER_Comp(sensing_signal_isac, SNR_val , iteration_i, num_subcarriers, r=r, t=t , T=T)
        #SER_val_vouras = SER_Comp(sensing_signal_vouras, SNR_val , iteration, num_subcarriers, r=r, t=t , T=T)

        SER_ISAC[i][v] = SER_val_isac
        #SER_VOURAS[i][v] = SER_val_vouras
        print(f"Done with SNR={SNR_val} at alpha=")

        # Theoretical curve
        SNR_lin = 10**(SNR_val / 10)
        SER_QAM[i][v] = 2*Q(np.sqrt(SNR_lin)) - (Q(np.sqrt(SNR_lin))**2)

        print (SER_val_isac)
        print (SER_QAM[i][v])
    

# -------------------------------------------------------------
    # תוספת לשמירת התוצאות ל-CSV בכל איטרציה של r, הוספה ללא דריסה (Append)
    # -------------------------------------------------------------
    csv_filename = 'SER_results_r5.csv'
    # 'a' (append) פותח את הקובץ להוספה. אם הוא לא קיים, הוא יווצר.
    with open(csv_filename, mode='a', newline='') as file:
        writer = csv.writer(file)
        
        # שורה ראשונה: ערכי ה-SNR
        writer.writerow(['SNR'] + SNR)
        
        # שורה שנייה: ערכי ה-SER (למשל עבור ISAC)
        writer.writerow([f'SER_ISAC_r={r}'] + SER_ISAC[i])
        #writer.writerow([f'SER_VOURAS_r={r}'] + SER_VOURAS[i])
        #writer.writerow([f'SER_QAM_r={r}'] + SER_QAM[i])
        
        # שורה ריקה לפי בקשתך
        writer.writerow([])
    # -------------------------------------------------------------


for k in range(H):
    # Semi-log scale (y-axis in log scale)
    plt.figure()
    
    # Theory (QPSK)
    plt.semilogy(SNR, SER_QAM[k], 
                 marker='s', linestyle='-', color="blue", linewidth=1.5, markersize=8, alpha=0.7,
                 label='Theoretical QPSK SER')

    # Vouras    
    #plt.semilogy(SNR, SER_VOURAS[k], 
    #             marker='*', linestyle='--', color="red", linewidth=1.5, markersize=8, 
    #             label='ISAC System SER (Existing)')
#
    # ISAC
    plt.semilogy(SNR, SER_ISAC[k], 
                 marker='o', linestyle='--', color="green", linewidth=1.5, markersize=8,
                 label='ISAC System SER (Proposed)') 


    plt.title(f'SER vs. SNR For r={r}', fontsize=16, fontweight='bold')
    plt.xlabel(r'$E_S$/$N_0$ (dB)')
    plt.ylabel('SER')
    plt.grid(True, which='major', linestyle='-', linewidth=0.8, color='gray', alpha=0.7)
    plt.grid(True, which='minor', linestyle='--', linewidth=0.5, color='lightgray', alpha=0.7)
    plt.legend(loc='lower left', framealpha=0.9, shadow=True)
    plt.tight_layout()

plt.savefig("SER_1259_r5_true")
plt.show()

