import numpy as np
import math

#溢出统计
overflow_count = 0

#输入格式
input_format_frac_bit = 7  # Q1.7

#内部格式
word_width = 18
frac_bits = word_width-2 
int_bits = word_width - frac_bits - 1 

min_val = - (1 << (word_width - 1))
max_val = (1 << (word_width - 1)) - 1
scale_factor = 1 << frac_bits

#引入offset,四舍五入，而不是截断
round_offset_mul = 1 << (frac_bits - 1)
round_offset_1 = 1 << 0  # 对应 >> 1
round_offset_2 = 1 << 1  # 对应 >> 2
round_offset_3 = 1 << 2  # 对应 >> 3

# 浮点FFT,使用NumPy
def float_fft_240(x):
    x_np = np.array([complex(r, i) for r, i in x])
    X_np = np.fft.fft(x_np)
    return [(v.real, v.imag) for v in X_np]

# 溢出截断
def saturate(value):
    global overflow_count
    if value > max_val:
        overflow_count += 1
        return max_val
    if value < min_val:
        overflow_count += 1
        return min_val
    return value

def float_to_fixed(value):
    return int(round(value * scale_factor))

def fixed_to_float(value):
    return float(value) / scale_factor

def fixed_complex_add(a, b):
    return (saturate(a[0] + b[0]), saturate(a[1] + b[1]))

def fixed_complex_sub(a, b):
    return (saturate(a[0] - b[0]), saturate(a[1] - b[1]))

def fixed_complex_mult(a, b):
    ar, ai = a; br, bi = b
    term1 = (np.int64(ar) * br + round_offset_mul) >> frac_bits
    term2 = (np.int64(ai) * bi + round_offset_mul) >> frac_bits
    term3 = (np.int64(ar) * bi + round_offset_mul) >> frac_bits
    term4 = (np.int64(ai) * br + round_offset_mul) >> frac_bits
    real = saturate(term1 - term2)
    imag = saturate(term3 + term4)
    return (real, imag)

# 定点旋转因子
_float_twiddle_table_cache = {}
def float_twiddle_factor(k, n):
    key = (k % n, n)
    if key in _float_twiddle_table_cache: return _float_twiddle_table_cache[key]
    angle = -2 * math.pi * k / n
    cosx, sinx = math.cos(angle), math.sin(angle)
    _float_twiddle_table_cache[key] = (cosx, sinx)
    return cosx, sinx

fixed_twiddle_table = {}
def fixed_twiddle_factor(k, n):
    key = (k % n, n)
    if key in fixed_twiddle_table: return fixed_twiddle_table[key]
    cosx, sinx = float_twiddle_factor(k, n)
    fixed_twiddle_table[key] = (float_to_fixed(cosx), float_to_fixed(sinx))
    return fixed_twiddle_table[key]

# 定点FFT函数，内部固定缩放
def fixed_fft_2(x):
    X0 = fixed_complex_add(x[0], x[1])
    X1 = fixed_complex_sub(x[0], x[1])
    return [((X0[0]+round_offset_1) >> 1, (X0[1]+round_offset_1) >> 1), ((X1[0]+round_offset_1) >> 1, (X1[1]+round_offset_1) >> 1)]

def fixed_fft_4(x):
    even = x[0::2]; odd = x[1::2]
    X_even = fixed_fft_2(even)
    X_odd = fixed_fft_2(odd)
    X = [None] * 4
    for k in range(2):
        tw = fixed_twiddle_factor(k, 4)
        t = fixed_complex_mult(X_odd[k], tw)
        X[k]   = ( (X_even[k][0] + t[0] + round_offset_1) >> 1, (X_even[k][1] + t[1] + round_offset_1) >> 1 )
        X[k+2] = ( (X_even[k][0] - t[0] + round_offset_1) >> 1, (X_even[k][1] - t[1] + round_offset_1) >> 1 )
    return X

def fixed_fft_8(x):
    even = x[0::2]; odd = x[1::2]
    X_even = fixed_fft_4(even)
    X_odd = fixed_fft_4(odd)
    X = [None] * 8
    for k in range(4):
        tw = fixed_twiddle_factor(k, 8)
        t = fixed_complex_mult(X_odd[k], tw)
        X[k]   = ( (X_even[k][0] + t[0] + round_offset_1) >> 1, (X_even[k][1] + t[1] + round_offset_1) >> 1 )
        X[k+4] = ( (X_even[k][0] - t[0] + round_offset_1) >> 1, (X_even[k][1] - t[1] + round_offset_1) >> 1 )
    return X

def fixed_fft_16(x):
    even = x[0::2]; odd = x[1::2]
    X_even = fixed_fft_8(even)
    X_odd = fixed_fft_8(odd)
    X = [None] * 16
    for k in range(8):
        tw = fixed_twiddle_factor(k, 16)
        t = fixed_complex_mult(X_odd[k], tw)
        X[k]   = ( (X_even[k][0] + t[0] + round_offset_1) >> 1, (X_even[k][1] + t[1] + round_offset_1) >> 1 )
        X[k+8] = ( (X_even[k][0] - t[0] + round_offset_1) >> 1, (X_even[k][1] - t[1] + round_offset_1) >> 1 )
    return X

def fixed_fft_3(x):
    W1 = fixed_twiddle_factor(1, 3); W2 = fixed_twiddle_factor(2, 3)
    t1 = fixed_complex_mult(x[1], W1); t2 = fixed_complex_mult(x[2], W2)
    t3 = fixed_complex_mult(x[1], W2); t4 = fixed_complex_mult(x[2], W1)
    X0 = fixed_complex_add(fixed_complex_add(x[0], x[1]), x[2])
    X1 = fixed_complex_add(x[0], fixed_complex_add(t1, t2))
    X2 = fixed_complex_add(x[0], fixed_complex_add(t3, t4))
    return [((X0[0] + round_offset_2) >> 2, (X0[1] + round_offset_2) >> 2), ((X1[0] + round_offset_2) >> 2, (X1[1] + round_offset_2) >> 2), ((X2[0] + round_offset_2) >> 2, (X2[1] + round_offset_2) >> 2)]

def fixed_fft_5(x):
    W = [fixed_twiddle_factor(k, 5) for k in range(5)]; X_unscaled = []
    X0 = (0, 0)
    for n in range(5): X0 = fixed_complex_add(X0, x[n])
    X_unscaled.append(X0)
    for k in range(1, 5):
        acc = (0, 0)
        for n in range(5): acc = fixed_complex_add(acc, fixed_complex_mult(x[n], W[(k*n)%5]))
        X_unscaled.append(acc)
    return [((r + round_offset_3) >> 3, (i + round_offset_3) >> 3) for r, i in X_unscaled]
    
def fixed_fft_15(x):
    x3 = [[x[5*r + i] for r in range(3)] for i in range(5)]
    X3 = [fixed_fft_3(xx) for xx in x3]
    Y = [[(0, 0) for _ in range(3)] for __ in range(5)]
    for i in range(5):
        for r in range(3): Y[i][r] = fixed_complex_mult(X3[i][r], fixed_twiddle_factor(i*r, 15))
    x5 = [[Y[i][l] for i in range(5)] for l in range(3)]
    X5 = [fixed_fft_5(xx) for xx in x5]
    X = [None]*15
    for l in range(3):
        for c in range(5): X[3*c + l] = X5[l][c]
    return X

def fixed_fft_240(x_fixed):
    x16 = [[x_fixed[15*r + i] for r in range(16)] for i in range(15)]
    X16 = [fixed_fft_16(xx) for xx in x16]
    Y = [[(0, 0) for _ in range(15)] for __ in range(16)]
    for m in range(16):
        for i in range(15):
            tw = fixed_twiddle_factor(i*m, 240)
            Y[m][i] = fixed_complex_mult(X16[i][m], tw)
    X15 = [fixed_fft_15(yy) for yy in Y]
    X = [None]*240
    for m in range(16):
        for l in range(15): X[16*l + m] = X15[m][l]
    return X

# --- 验证与对比 ---
if __name__ == "__main__":

    N_POINTS = 240
    fs = 2400
    t = np.arange(N_POINTS) / fs
    
    x_float_signal = 0.6 * np.sin(2*np.pi*15*t) + 0.5 * np.cos(2*np.pi*40*t)

    #np.random.seed(42)
    #x_float_signal = 2 * np.random.rand(240) - 1

    x_float_input = [(val, 0.0) for val in x_float_signal]

    x_8bit = np.round(x_float_signal * (2**input_format_frac_bit -1)).astype(np.int8)

    x_8bit_float_input = [(val / (2**input_format_frac_bit), 0.0) for val in x_8bit]

    shift_amount = frac_bits - input_format_frac_bit

    x_fixed_input = [(int(val) << shift_amount, 0) for val in x_8bit]

   
    x_float = float_fft_240(x_float_input)

    x_8bit_float=float_fft_240(x_8bit_float_input)
    
    x_fixed_int = fixed_fft_240(x_fixed_input)
    
    #总缩放9位
    total_scaling_factor = (1 << 4) * (1 << (2 + 3))
    x_fixed_as_float = [(fixed_to_float(v[0] * total_scaling_factor), 
                         fixed_to_float(v[1] * total_scaling_factor)) for v in x_fixed_int]
    
    signal_power = sum(v[0]**2 + v[1]**2 for v in x_float)
    noise_power1 = sum((v[0] - f[0])**2 + (v[1] - f[1])**2 for v, f in zip(x_float, x_8bit_float))
    sqnr1 = 10 * math.log10(signal_power / noise_power1) if noise_power1 > 0 else float('inf')

    noise_power2 = sum((v[0] - c[0])**2 + (v[1] - c[1])**2 for v, c in zip(x_float, x_fixed_as_float))
    sqnr2 = 10 * math.log10(signal_power / noise_power2) if noise_power2 > 0 else float('inf')

  
  
    print(f"定点FFT性能评估 (输入: Q1.{input_format_frac_bit}, 内部: Q{int_bits}.{frac_bits}, 总宽: {word_width}-bit)")
    print(f" \n 量化8bit浮点fft信噪比 (SQNR): {sqnr1:.2f} dB")
    print(f" \n 定点fft信噪比 (SQNR): {sqnr2:.2f} dB")
    if overflow_count > 0:
        print(f"\n 在定点运算过程中总共发生了 {overflow_count} 次溢")
    else:
        print("\n  在定点运算过程中没有检测到溢出")

