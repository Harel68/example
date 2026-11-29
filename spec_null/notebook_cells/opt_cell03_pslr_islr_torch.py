def calculate_mf_pslr_islr_torch(signal, db=False):
    
    matched_filter = torch.conj(torch.flip(signal, dims=[0]))
    
    conv_len = signal.shape[0] + matched_filter.shape[0] - 1
    mf = torch.fft.ifft(torch.fft.fft(signal, n=conv_len) * torch.fft.fft(matched_filter, n=conv_len))
    

    mf_abs = torch.abs(mf)
    mf_db = 20 * torch.log10(mf_abs + 1e-20)
    
    # PSLR Calculation
    center_idx = torch.argmax(mf_db)
    main_lobe_width_seconds = 2 / B
    margin_samples = int((main_lobe_width_seconds / 2) * Fs)
    left_side = mf_db[:center_idx - margin_samples]
    right_side = mf_db[center_idx + margin_samples:]

    mainlobe_region = mf_db[center_idx - margin_samples:center_idx + margin_samples]
    sidelobe_region = torch.cat((left_side, right_side))

    max_sidelobe_db = torch.max(sidelobe_region)
    max_mainlobe_db = torch.max(mainlobe_region)

    # ISLR calculation 
    n_main = torch.arange(len(mf_db[center_idx - margin_samples : center_idx + margin_samples]), dtype=mf_abs.dtype, device=mf_abs.device)
    n_left = torch.arange(len(left_side), dtype=mf_abs.dtype, device=mf_abs.device)
    n_right = torch.arange(len(right_side), dtype=mf_abs.dtype, device=mf_abs.device)
    
    main_lobe_linear = mf_abs[center_idx - margin_samples : center_idx + margin_samples]
    left_side_linear = mf_abs[:center_idx - margin_samples]
    right_side_linear = mf_abs[center_idx + margin_samples:] 

    main_lobe_energy = torch.trapezoid(main_lobe_linear ** 2, x=n_main)
    sidelobe_energy = torch.trapezoid(left_side_linear ** 2, x=n_left) + torch.trapezoid(right_side_linear ** 2, x=n_right)
    
    if db:
        # PSLR כערך שלילי (Sidelobe vs Mainlobe)
        pslr = max_sidelobe_db - max_mainlobe_db
        islr = 10 * torch.log10(sidelobe_energy / (main_lobe_energy + 1e-40))
    else:
        # בחישוב ליניארי - עבודה ישירה עם הערכים הליניאריים
        sidelobes = torch.cat((left_side_linear, right_side_linear))
        p = 10 
        
        # max_sidelobe_linear = torch.sum(sidelobes ** p) ** (1/p)
        max_sidelobe_linear = torch.max(torch.cat((left_side_linear, right_side_linear)))
        max_mainlobe_linear = torch.max(main_lobe_linear)
        
        pslr = max_sidelobe_linear / (max_mainlobe_linear + 1e-40)
        pslr = pslr**2
        islr = sidelobe_energy / (main_lobe_energy + 1e-40)
        


    return mf_db, pslr, islr

    #TODO change len()/2 to max or argmax 