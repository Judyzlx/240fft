# 基于radix-2/3/5混合基的240点FFT实现，只用加法器和乘法器，并统计数量
add_count = 0
mul_count = 0

def complex_add(a, b):
    global add_count
    add_count += 2
    return (a[0] + b[0], a[1] + b[1])

def complex_sub(a, b):
    global add_count
    add_count += 2
    return (a[0] - b[0], a[1] - b[1])

def complex_mult(a, b):
    global mul_count, add_count
    mul_count += 4
    add_count += 2
    real = a[0] * b[0] - a[1] * b[1]
    imag = a[0] * b[1] + a[1] * b[0]
    return (real, imag)

twiddle_table = {}
def twiddle_factor(k, N):
    key = (k % N, N)
    if key in twiddle_table:
        return twiddle_table[key]
    # 用math库的高精度sin/cos查表
    import math
    x = -2 * math.pi * (k % N) / N
    cosx = math.cos(x)
    sinx = math.sin(x)
    twiddle_table[key] = (cosx, sinx)
    return (cosx, sinx)

# 预先填充所有需要的旋转因子
def precompute_twiddles():
    for N in [3, 4, 5, 8, 15, 16, 240]:
        for k in range(N):
            twiddle_factor(k, N)
    # 240点FFT还会用到i*m, 0<=i<15, 0<=m<16
    for i in range(15):
        for m in range(16):
            twiddle_factor(i*m, 240)

def fft_2(x):
    X0 = complex_add(x[0], x[1])
    X1 = complex_sub(x[0], x[1])
    return [X0, X1]

def fft_3(x):
    W1 = twiddle_factor(1, 3)
    W2 = twiddle_factor(2, 3)
    t1 = complex_mult(x[1], W1)
    t2 = complex_mult(x[2], W2)
    X0 = complex_add(complex_add(x[0], x[1]), x[2])
    X1 = complex_add(x[0], complex_add(t1, t2))
    t3 = complex_mult(x[1], W2)
    t4 = complex_mult(x[2], W1)
    X2 = complex_add(x[0], complex_add(t3, t4))
    return [X0, X1, X2]

def fft_5(x):
    W = [twiddle_factor(k, 5) for k in range(5)]
    X = []
    
    # k=0: 所有旋转因子都是1，直接求和
    X0 = x[0]
    for n in range(1, 5):
        X0 = complex_add(X0, x[n])
    X.append(X0)
    
    # k=1,2,3,4: 需要旋转因子
    for k in range(1, 5):
        acc = (0.0, 0.0)
        for n in range(5):
            if (k*n) % 5 == 0:
                # 当k*n是5的倍数时，旋转因子为1
                acc = complex_add(acc, x[n])
            else:
                acc = complex_add(acc, complex_mult(x[n], W[(k*n)%5]))
        X.append(acc)
    return X

def fft_4(x):
    even = [x[0], x[2]]
    odd = [x[1], x[3]]
    X_even = fft_2(even)
    X_odd = fft_2(odd)
    X = [None]*4
    
    # k=0: twiddle_factor(0, 4) = 1，直接使用
    t0 = X_odd[0]
    X[0] = complex_add(X_even[0], t0)
    X[2] = complex_sub(X_even[0], t0)
    
    # k=1: twiddle_factor(1, 4) = -j，手动计算 x * (-j) = (x.imag, -x.real)
    t1 = (X_odd[1][1], -X_odd[1][0])  # 乘以-j的优化
    X[1] = complex_add(X_even[1], t1)
    X[3] = complex_sub(X_even[1], t1)
    
    return X

def fft_8(x):
    even = [x[i] for i in range(0, 8, 2)]
    odd = [x[i] for i in range(1, 8, 2)]
    X_even = fft_4(even)
    X_odd = fft_4(odd)
    X = [None]*8
    
    sqrt2_half = 0.7071067811865476  # √2/2
    
    for k in range(4):
        if k == 0:
            # twiddle_factor(0, 8) = 1，直接使用
            t = X_odd[k]
        elif k == 1:
            # twiddle_factor(1, 8) = (√2/2, -√2/2)
            # 优化：√2/2 * (a+b, -a+b) = √2/2 * (real+imag, -real+imag)
            a = X_odd[k][0]
            b = X_odd[k][1]
            t = (sqrt2_half * (a + b), sqrt2_half * (-a + b))
        elif k == 2:
            # twiddle_factor(2, 8) = (0, -1) = -j，优化
            t = (X_odd[k][1], -X_odd[k][0])
        else:  # k == 3
            # twiddle_factor(3, 8) = (-√2/2, -√2/2)
            # 优化：-√2/2 * (a-b, a+b) = -√2/2 * (real-imag, real+imag)
            a = X_odd[k][0]
            b = X_odd[k][1]
            t = (-sqrt2_half * (a - b), -sqrt2_half * (a + b))
        
        X[k] = complex_add(X_even[k], t)
        X[k+4] = complex_sub(X_even[k], t)
    return X

def fft_16(x):
    even = [x[i] for i in range(0, 16, 2)]
    odd = [x[i] for i in range(1, 16, 2)]
    X_even = fft_8(even)
    X_odd = fft_8(odd)
    X = [None]*16
    
    sqrt2_half = 0.7071067811865476  # √2/2
    
    for k in range(8):
        if k == 0:
            # twiddle_factor(0, 16) = 1，直接使用
            t = X_odd[k]
        elif k == 2:
            # twiddle_factor(2, 16) = (√2/2, -√2/2)
            a = X_odd[k][0]
            b = X_odd[k][1]
            t = (sqrt2_half * (a + b), sqrt2_half * (-a + b))
        elif k == 4:
            # twiddle_factor(4, 16) = (0, -1) = -j，优化
            t = (X_odd[k][1], -X_odd[k][0])
        elif k == 6:
            # twiddle_factor(6, 16) = (-√2/2, -√2/2)
            a = X_odd[k][0]
            b = X_odd[k][1]
            t = (-sqrt2_half * (a - b), -sqrt2_half * (a + b))
        else:
            # 其他角度需要一般乘法
            tw = twiddle_factor(k, 16)
            t = complex_mult(X_odd[k], tw)
        
        X[k] = complex_add(X_even[k], t)
        X[k+8] = complex_sub(X_even[k], t)
    return X

def fft_15(x):
    x3 = [[x[5*r + i] for r in range(3)] for i in range(5)]
    X3 = [fft_3(xx) for xx in x3]
    Y = [[(0.0, 0.0) for _ in range(3)] for __ in range(5)]
    for i in range(5):
        for r in range(3):
            if (i*r) % 15 == 0:
                # twiddle_factor(0, 15) = 1，直接赋值
                Y[i][r] = X3[i][r]
            else:
                tw = twiddle_factor(i*r, 15)
                Y[i][r] = complex_mult(X3[i][r], tw)
    x5 = [[Y[i][l] for i in range(5)] for l in range(3)]
    X5 = [fft_5(xx) for xx in x5]
    X = [None]*15
    for l in range(3):
        for c in range(5):
            X[3*c + l] = X5[l][c]
    return X

def fft_240_16x15(x):
    """16×15分解的240点FFT：先算16点"""
    # 阶段1：15个16点FFT
    x16 = [[x[15*r + i] for r in range(16)] for i in range(15)]
    X16 = [fft_16(xx) for xx in x16]
    
    # 阶段2：旋转因子 W_240^(i*m)
    Y = [[(0.0, 0.0) for _ in range(15)] for __ in range(16)]
    sqrt2_half = 0.7071067811865476  # √2/2
    
    for m in range(16):
        for i in range(15):
            tw = twiddle_factor(i*m, 240)
            if tw == (1.0, 0.0):
                Y[m][i] = X16[i][m]
            elif tw == (-1.0, 0.0):
                Y[m][i] = (-X16[i][m][0], -X16[i][m][1])
            elif tw == (0.0, 1.0):
                Y[m][i] = (-X16[i][m][1], X16[i][m][0])
            elif tw == (0.0, -1.0):
                Y[m][i] = (X16[i][m][1], -X16[i][m][0])
            elif abs(tw[0] - sqrt2_half) < 1e-10 and abs(tw[1] + sqrt2_half) < 1e-10:
                # 45°: (√2/2, -√2/2)
                a, b = X16[i][m][0], X16[i][m][1]
                Y[m][i] = (sqrt2_half * (a + b), sqrt2_half * (-a + b))
            elif abs(tw[0] + sqrt2_half) < 1e-10 and abs(tw[1] + sqrt2_half) < 1e-10:
                # 135°: (-√2/2, -√2/2)
                a, b = X16[i][m][0], X16[i][m][1]
                Y[m][i] = (-sqrt2_half * (a - b), -sqrt2_half * (a + b))
            elif abs(tw[0] + sqrt2_half) < 1e-10 and abs(tw[1] - sqrt2_half) < 1e-10:
                # 225°: (-√2/2, √2/2)
                a, b = X16[i][m][0], X16[i][m][1]
                Y[m][i] = (-sqrt2_half * (a + b), sqrt2_half * (a - b))
            elif abs(tw[0] - sqrt2_half) < 1e-10 and abs(tw[1] - sqrt2_half) < 1e-10:
                # 315°: (√2/2, √2/2)
                a, b = X16[i][m][0], X16[i][m][1]
                Y[m][i] = (sqrt2_half * (a - b), sqrt2_half * (a + b))
            else:
                Y[m][i] = complex_mult(X16[i][m], tw)
    
    # 阶段3：16个15点FFT
    X15 = [fft_15(yy) for yy in Y]
    
    # 最终重排：X[16*l + m] = X15[m][l]
    X = [None]*240
    for m in range(16):
        for l in range(15):
            X[16*l + m] = X15[m][l]
    
    return X

if __name__ == "__main__":
    import numpy as np
    precompute_twiddles()
    np.random.seed(42)
    x = np.random.rand(240).astype(np.float64)
    x_complex = [(v, 0.0) for v in x]
    
    # 测试16×15分解
    add_count = mul_count = 0
    X_my = fft_240_16x15(x_complex)
    X_np = np.fft.fft(x)
    
    print("240点FFT结果验证（16×15分解，先算16点）")
    print("=" * 80)
    print("┌──────┬─────────────────┬─────────────────┬─────────────────┬──────────┐")
    print("│ 点号 │ 自实现结果      │ NumPy参考结果   │ 绝对误差        │ 状态     │")
    print("├──────┼─────────────────┼─────────────────┼─────────────────┼──────────┤")
    
    max_error = 0.0
    all_correct = True
    
    for i in range(240):
        my_real = round(X_my[i][0], 6)
        my_imag = round(X_my[i][1], 6)
        np_real = round(X_np[i].real, 6)
        np_imag = round(X_np[i].imag, 6)
        
        err_real = abs(my_real - np_real)
        err_imag = abs(my_imag - np_imag)
        total_error = max(err_real, err_imag)
        max_error = max(max_error, total_error)
        
        is_correct = total_error < 1e-10
        status = "正确" if is_correct else " 错误"
        if not is_correct:
            all_correct = False
        
        # 只显示前10个和后10个点，中间的用省略号
        if i < 10 or i >= 230:
            print(f"│ {i:4d} │ {my_real:7.3f}{my_imag:+7.3f}j │ {np_real:7.3f}{np_imag:+7.3f}j │ {total_error:13.2e}   │ {status} │")
        elif i == 10:
            print("│  ... │       ...       │       ...       │       ...       │   ...    │")
    
    print("└──────┴─────────────────┴─────────────────┴─────────────────┴──────────┘")
    
    print(f"\n验证统计:")
    print(f"  • 验证点数: 240")
    print(f"  • 最大误差: {max_error:.2e}")
    print(f"  • 整体状态: {' 全部正确!' if all_correct else '  存在误差'}")
    print(f"  • 总加法次数: {add_count}")
    print(f"  • 总乘法次数: {mul_count}")
    
    # 错误点统计
    error_count = sum(1 for i in range(240) 
                     if max(abs(X_my[i][0] - X_np[i].real), abs(X_my[i][1] - X_np[i].imag)) >= 1e-10)
    print(f"  • 错误点数: {error_count}/240")
