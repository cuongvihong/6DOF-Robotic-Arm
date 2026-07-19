import numpy as np

def MDH(d, theta, a_i_1, alpha_i_1):
    """Modified DH transform"""
    return np.array([
        [np.cos(theta), -np.sin(theta), 0, a_i_1],
        [np.cos(alpha_i_1) * np.sin(theta), np.cos(alpha_i_1) * np.cos(theta), -np.sin(alpha_i_1), -d * np.sin(alpha_i_1)],
        [np.sin(alpha_i_1) * np.sin(theta), np.sin(alpha_i_1) * np.cos(theta),  np.cos(alpha_i_1),  d * np.cos(alpha_i_1)],
        [0, 0, 0, 1]
    ], dtype=float)

def forward_kinematics(q1, q2, q3, q4, q5, q6):
    # Thông số hình học
    d1 = 37.5
    d2 = 146.7
    d3 = 15
    l2 = 160
    l3 = 138.1
    l4 = 20

    T1 = MDH(146.7, q1, 0, 0)
    T2 = MDH(0, -(np.pi/2) + q2, 37.5, -np.pi/2)
    T3 = MDH(0, q3, 160, 0)
    T4 = MDH(35 + 103.1, q4, 15, -np.pi/2)
    T5 = MDH(0, q5, 0, np.pi/2)
    T6 = MDH(0, q6, 0, -np.pi/2)
    T7 = MDH(20, 0, 0, 0)

    return T1 @ T2 @ T3 @ T4 @ T5 @ T6 @ T7

def deg2rad_list(deg_list):
    return [np.deg2rad(x) for x in deg_list]

def main():
    print("=== Forward Kinematics (MDH) ===")
    print("Nhập 6 góc khớp theo ĐỘ")
    print("Gõ 'q' để thoát\n")

    np.set_printoptions(precision=6, suppress=True)

    while True:
        s = input("q1 q2 q3 q4 q5 q6 (deg) > ").strip()

        if s.lower() == 'q':
            print("Thoát chương trình.")
            break

        parts = s.split()
        if len(parts) != 6:
            print("❌ Vui lòng nhập đúng 6 giá trị hoặc 'q' để thoát.\n")
            continue

        try:
            q_deg = [float(x) for x in parts]
        except ValueError:
            print("❌ Giá trị nhập không hợp lệ.\n")
            continue

        q_rad = deg2rad_list(q_deg)
        T07 = forward_kinematics(*q_rad)

        print("\nT07 =")
        print(T07)

        pos = T07[:3, 3]
        print("Position (x, y, z) =", pos, "\n")

if __name__ == "__main__":
    main()
