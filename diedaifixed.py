import numpy as np
import math

# --- 定点参数定义 ---
# 输入格式 Q1.7
INPUT_FRAC_BITS = 7

# 内部格式 Q1.22 (1个符号位, 1个整数位, 22个小数位)
WORD_WIDTH = 14 
FRAC_BITS = WORD_WIDTH-2
INT_BITS = WORD_WIDTH - FRAC_BITS - 1

# 根据位宽计算参数
MIN_VAL = -(1 << (WORD_WIDTH - 1))
MAX_VAL = (1 << (WORD_WIDTH - 1)) - 1
SCALE_FACTOR = 1 << FRAC_BITS

# 四舍五入偏移量 (用于乘法和缩放)
ROUND_OFFSET_MULT = 1 << (FRAC_BITS - 1)
# 动态计算右移的四舍五入偏移
def get_round_offset_shift(bits):
    if bits <= 0: return 0
    return 1 << (bits - 1)

# --- 定点运算工具函数 ---
def saturate(value):
    """溢出截断"""
    # 此函数现在主要用于标量，数组饱和由np.clip处理
    if value > MAX_VAL:
        return MAX_VAL
    if value < MIN_VAL:
        return MIN_VAL
    return int(value)

def float_to_fixed(value, frac_bits):
    """浮点到定点转换 (支持标量和数组)"""
    return np.round(value * (1 << frac_bits)).astype(np.int64)

def fixed_to_float(value, frac_bits):
    """定点到浮点转换"""
    if isinstance(value, np.ndarray):
        return value.astype(np.float64) / (1 << frac_bits)
    else:
        return float(value) / (1 << frac_bits)

def fixed_complex_add(a, b):
    """定点复数加法"""
    return (saturate(a[0] + b[0]), saturate(a[1] + b[1]))

def fixed_complex_sub(a, b):
    """定点复数减法"""
    return (saturate(a[0] - b[0]), saturate(a[1] - b[1]))

def fixed_complex_mult(a, b):
    """定点复数乘法"""
    ar, ai = a
    br, bi = b
    # 使用64位整数避免中间结果溢出
    term1 = (np.int64(ar) * br + ROUND_OFFSET_MULT) >> FRAC_BITS
    term2 = (np.int64(ai) * bi + ROUND_OFFSET_MULT) >> FRAC_BITS
    term3 = (np.int64(ar) * bi + ROUND_OFFSET_MULT) >> FRAC_BITS
    term4 = (np.int64(ai) * br + ROUND_OFFSET_MULT) >> FRAC_BITS
    real = saturate(term1 - term2)
    imag = saturate(term3 + term4)
    return (real, imag)

def bit_reverse_array(arr):
    """比特倒序 (索引操作，与数据类型无关)"""
    n = len(arr)
    n_bits = int(np.log2(n))
    indices = np.arange(n)
    reversed_indices = np.array([int(f'{i:0{n_bits}b}'[::-1], 2) for i in indices])
    return arr[reversed_indices]

# --- 块浮点检查与缩放函数 (已修正和优化) ---
def check_and_scale(data_block, threshold, shift_bits, global_shift_count):
    # 高效地找到整个块中实部和虚部的最大绝对值
    max_abs_r = np.max(np.abs(data_block['real']))
    max_abs_i = np.max(np.abs(data_block['imag']))
    max_abs = max(max_abs_r, max_abs_i)
    
    # 如果有溢出风险，则对整个块进行缩放
    if max_abs >= threshold:
        offset = get_round_offset_shift(shift_bits)
        
        # 创建一个新的结构化数组来存储缩放后的结果
        scaled_block = np.zeros_like(data_block)
        
        # 对实部和虚部分别进行带偏移的右移 (向量化操作)
        # 使用64位整数进行中间计算以防止偏移加法本身溢出
        scaled_r = (data_block['real'].astype(np.int64) + offset) >> shift_bits
        scaled_i = (data_block['imag'].astype(np.int64) + offset) >> shift_bits
        
        # 使用np.clip进行高效的饱和操作
        scaled_block['real'] = np.clip(scaled_r, MIN_VAL, MAX_VAL)
        scaled_block['imag'] = np.clip(scaled_i, MIN_VAL, MAX_VAL)
        
        return scaled_block, global_shift_count + shift_bits
    else:
        return data_block, global_shift_count

# --- 手动定点FFT/DFT函数 ---
def fft_16_point_fixed(matrix, global_shift_count):
    current_data = matrix.copy()
    
    for stage in range(1, 5):
        # 根据您的规则，在第2,3,4级前检查
        if stage >= 2:
            threshold = MAX_VAL / 2
            current_data, global_shift_count = check_and_scale(current_data, threshold, 1, global_shift_count)

        # 蝶形运算
        block_size = 1 << stage
        half_block = block_size >> 1
        
        for i in range(15): # 遍历每一行
            # 为每一行重新计算旋转因子表
            w_step_float = np.exp(-2j * np.pi / block_size)
            w_float_table = np.power(w_step_float, np.arange(half_block))
            w_table = np.zeros(half_block, dtype=[('real', 'i4'), ('imag', 'i4')])
            w_table['real'] = float_to_fixed(w_float_table.real, FRAC_BITS)
            w_table['imag'] = float_to_fixed(w_float_table.imag, FRAC_BITS)

            for k in range(0, 16, block_size):
                for j in range(half_block):
                    idx1 = k + j
                    idx2 = k + j + half_block
                    
                    u = (current_data[i, idx1]['real'], current_data[i, idx1]['imag'])
                    v = (current_data[i, idx2]['real'], current_data[i, idx2]['imag'])
                    w = (w_table[j]['real'], w_table[j]['imag'])
                    
                    t = fixed_complex_mult(w, v)
                    
                    res_add = fixed_complex_add(u, t)
                    res_sub = fixed_complex_sub(u, t)

                    current_data[i, idx1]['real'], current_data[i, idx1]['imag'] = res_add
                    current_data[i, idx2]['real'], current_data[i, idx2]['imag'] = res_sub

    return current_data, global_shift_count

def dft_3_point_fixed(arr):
    x = arr
    X = np.zeros(3, dtype=[('real', 'i4'), ('imag', 'i4')])
    
    # 预计算旋转因子
    w_float_table = np.exp(-2j * np.pi * np.arange(3) / 3)
    w_table = np.zeros(3, dtype=[('real', 'i4'), ('imag', 'i4')])
    w_table['real'] = float_to_fixed(w_float_table.real, FRAC_BITS)
    w_table['imag'] = float_to_fixed(w_float_table.imag, FRAC_BITS)

    for k in range(3):
        s = (0, 0)
        for n in range(3):
            w = (w_table[(k * n) % 3]['real'], w_table[(k * n) % 3]['imag'])
            term = fixed_complex_mult((x[n]['real'], x[n]['imag']), w)
            s = fixed_complex_add(s, term)
        X[k]['real'], X[k]['imag'] = s
    return X

def dft_5_point_fixed(arr):
    x = arr
    X = np.zeros(5, dtype=[('real', 'i4'), ('imag', 'i4')])

    # 预计算旋转因子
    w_float_table = np.exp(-2j * np.pi * np.arange(5) / 5)
    w_table = np.zeros(5, dtype=[('real', 'i4'), ('imag', 'i4')])
    w_table['real'] = float_to_fixed(w_float_table.real, FRAC_BITS)
    w_table['imag'] = float_to_fixed(w_float_table.imag, FRAC_BITS)

    for k in range(5):
        s = (0, 0)
        for n in range(5):
            w = (w_table[(k * n) % 5]['real'], w_table[(k * n) % 5]['imag'])
            term = fixed_complex_mult((x[n]['real'], x[n]['imag']), w)
            s = fixed_complex_add(s, term)
        X[k]['real'], X[k]['imag'] = s
    return X

if __name__ == "__main__":
    # --- 步骤 1：信号生成与定点化输入 ---
    N_POINTS = 240
    x_float_signal = 0.6 * np.sin(2 * np.pi * 15 * np.arange(N_POINTS) / 2400) + 0.4 * np.cos(2 * np.pi * 40 * np.arange(N_POINTS) / 2400)
    
    # 量化为Q1.7
    x_q1_7 = float_to_fixed(x_float_signal, INPUT_FRAC_BITS)
    # 转换为内部格式 (左移 22-7=15 位)
    x_internal_q = x_q1_7 << (FRAC_BITS - INPUT_FRAC_BITS)
    
    # 创建结构化数组来存储复数
    x_fixed_complex = np.zeros(N_POINTS, dtype=[('real', 'i4'), ('imag', 'i4')])
    x_fixed_complex['real'] = x_internal_q
    
    global_shift_count = 0
    
    # --- 步骤 2 & 3：重排与比特倒序 ---
    matrix_15x16_fixed = np.zeros((15, 16), dtype=[('real', 'i4'), ('imag', 'i4')])
    for r in range(15):
        for c in range(16):
            matrix_15x16_fixed[r, c] = x_fixed_complex[r + c * 15]
    matrix_bit_reversed_fixed = np.array([bit_reverse_array(row) for row in matrix_15x16_fixed])

    # --- 步骤 4：行内16点FFT (定点块浮点) ---
    matrix_fft16_fixed, global_shift_count = fft_16_point_fixed(matrix_bit_reversed_fixed, global_shift_count)

    # --- 步骤 5：乘以主旋转因子 ---
    r_main = np.arange(15).reshape(15, 1)
    c_main = np.arange(16)
    twiddle_240_float = np.exp(-2j * np.pi * (r_main * c_main) / 240)
    twiddle_240_fixed_r = float_to_fixed(twiddle_240_float.real, FRAC_BITS)
    twiddle_240_fixed_i = float_to_fixed(twiddle_240_float.imag, FRAC_BITS)
    
    matrix_twiddled_fixed = np.zeros_like(matrix_15x16_fixed)
    for r in range(15):
        for c in range(16):
            a = (matrix_fft16_fixed[r, c]['real'], matrix_fft16_fixed[r, c]['imag'])
            b = (twiddle_240_fixed_r[r, c], twiddle_240_fixed_i[r, c])
            res = fixed_complex_mult(a, b)
            matrix_twiddled_fixed[r,c]['real'], matrix_twiddled_fixed[r,c]['imag'] = res

    # --- 步骤 6：列向重排 ---
    matrix_T_fixed = matrix_twiddled_fixed.T
    tensor_16x5x3_fixed = np.zeros((16, 5, 3), dtype=[('real', 'i4'), ('imag', 'i4')])
    for i in range(16):
        reshaped_row = matrix_T_fixed[i].reshape(3, 5).T
        tensor_16x5x3_fixed[i] = reshaped_row

    # --- 步骤 7：行向3点DFT ---
    threshold_3dft = MAX_VAL / 4
    tensor_16x5x3_fixed, global_shift_count = check_and_scale(tensor_16x5x3_fixed, threshold_3dft, 2, global_shift_count)
    tensor_fft3_fixed = np.zeros_like(tensor_16x5x3_fixed)
    for i in range(16):
        for j in range(5):
            tensor_fft3_fixed[i, j, :] = dft_3_point_fixed(tensor_16x5x3_fixed[i, j, :])

    # --- 步骤 8：乘以混合基旋转因子 ---
    r_mix = np.arange(5).reshape(1, 5, 1)
    c_mix = np.arange(3).reshape(1, 1, 3)
    twiddle_15_float = np.exp(-2j * np.pi * (r_mix * c_mix) / 15)
    twiddle_15_fixed_r = float_to_fixed(twiddle_15_float.real, FRAC_BITS)
    twiddle_15_fixed_i = float_to_fixed(twiddle_15_float.imag, FRAC_BITS)
    
    tensor_twiddled15_fixed = np.zeros_like(tensor_fft3_fixed)
    for i in range(16):
      for j in range(5):
        for k in range(3):
            a = (tensor_fft3_fixed[i,j,k]['real'], tensor_fft3_fixed[i,j,k]['imag'])
            b = (twiddle_15_fixed_r[0, j, k], twiddle_15_fixed_i[0, j, k])
            res = fixed_complex_mult(a, b)
            tensor_twiddled15_fixed[i,j,k]['real'], tensor_twiddled15_fixed[i,j,k]['imag'] = res

    # --- 步骤 9：列向5点DFT ---
    threshold_5dft = MAX_VAL / 8
    tensor_twiddled15_fixed, global_shift_count = check_and_scale(tensor_twiddled15_fixed, threshold_5dft, 3, global_shift_count)
    tensor_fft5_fixed = np.zeros_like(tensor_twiddled15_fixed)
    for i in range(16):
        for k in range(3):
            tensor_fft5_fixed[i, :, k] = dft_5_point_fixed(tensor_twiddled15_fixed[i, :, k])

    # --- 步骤 10 & 11：拼接 ---
    matrix_16x15_fixed = tensor_fft5_fixed.reshape(16, 15)
    my_fft_result_fixed = matrix_16x15_fixed.T.flatten()

    # --- 步骤 12：验证 ---
    # 理想浮点结果
    x_complex_float = x_float_signal.astype(np.complex128)
    numpy_fft_result_float = np.fft.fft(x_complex_float)

    # 量化后的定点数据转为浮点，调用 numpy FFT
    r_quant = fixed_to_float(x_fixed_complex['real'], FRAC_BITS)
    i_quant = fixed_to_float(x_fixed_complex['imag'], FRAC_BITS)
    x_quantized_float = r_quant + 1j * i_quant
    numpy_fft_quantized = np.fft.fft(x_quantized_float)

    # 计算量化信噪比（输入量化误差）
    signal_power = np.sum(np.abs(numpy_fft_result_float)**2)
    noise_power_quant = np.sum(np.abs(numpy_fft_result_float - numpy_fft_quantized)**2)
    sqnr_quant = 10 * math.log10(signal_power / noise_power_quant) if noise_power_quant > 0 else float('inf')

    # 原定点FFT结果转浮点并补偿缩放
    r_float = fixed_to_float(my_fft_result_fixed['real'], FRAC_BITS)
    i_float = fixed_to_float(my_fft_result_fixed['imag'], FRAC_BITS)
    my_fft_result_as_float = (r_float + 1j * i_float) * (2**global_shift_count)

    # 定点FFT信噪比
    noise_power_fixed = np.sum(np.abs(numpy_fft_result_float - my_fft_result_as_float)**2)
    sqnr_fixed = 10 * math.log10(signal_power / noise_power_fixed) if noise_power_fixed > 0 else float('inf')

    print(f"定点FFT (Q{INT_BITS+1}.{FRAC_BITS}) vs 浮点FFT")
    print(f"总共发生了 {global_shift_count} 位块右移。")
    print(f"量化后信噪比 (SQNR): {sqnr_quant:.2f} dB")
    print(f"定点FFT信噪比 (SQNR): {sqnr_fixed:.2f} dB")
   

