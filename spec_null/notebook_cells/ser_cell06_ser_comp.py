def SER_Comp(sensing_signal, SNR_val , iteration_count, num_subcarriers, r, t=t , T=T, return_isac = False, seed=42):

    alpha = r**2/(1+r**2)
    equal_num_isac = 0
    data_sent = 0
    for i in range(int(iteration_count)):

        #Constructing the Data 
        num_subcarriers = 64
        num_guards = 11
        num_pilots = 4

        num_active = num_subcarriers - num_guards - num_pilots -1

        bits = np.random.randint(0, 2, num_active*2)
        QPSK_data = QPSK_modulation(bits)        
        OFDM_signal = OFDM(QPSK_data, t=t, num=num_subcarriers, normalize=True)

        #Combine the signals
        #isac_signal = sensing_signal + np.sqrt(1-alpha)*OFDM_signal
        isac_signal = sensing_signal + np.sqrt(1-alpha) * OFDM_signal

        # Passing the Signals through the channel
        r_t_isac = channel(isac_signal=isac_signal, ofdm_signal=OFDM_signal, SNR_val=SNR_val,alpha=alpha, seed=42)
        z_n_isac = receiver(r_t_isac, t=t, T=T)

    
        real_part_isac = np.where(np.real(z_n_isac) >= 0, 1, -1)
        imag_part_isac = np.where(np.imag(z_n_isac) >= 0, 1, -1)
        c_hat_isac = (real_part_isac + 1j * imag_part_isac) / np.sqrt(2)
        #equal_num_isac += np.sum(np.isclose(QPSK_data, c_hat_isac))
        equal_num_isac += np.sum(QPSK_data == c_hat_isac)   
    
        data_sent += len(QPSK_data)

        if i % 1000 == 0:
            print("iteration: ", i)
            
   
    SER_val = 1 - (equal_num_isac / data_sent)

    print(f"In SNR ({SNR_val})")
    print(f" ISAC {equal_num_isac} from : {data_sent}")

    if return_isac:
        return SER_val , isac_signal
    return SER_val 