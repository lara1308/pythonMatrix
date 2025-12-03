import sys

class LinearSystemSolver:

    def __init__(self):
        self.epsilon = 1e-10

    # [공통 출력] Ax = b 꼴 행렬 출력
    def print_matrix(self, matrix, title="Matrix"):
        print(f"\n[ {title} ]")
        print("-" * (len(matrix[0]) * 10 + 2))
        for row in matrix:
            coeffs = row[:-1]
            last = row[-1]
            row_str = "".join(f"{val:8.2f}" for val in coeffs)
            last_str = f"{last:8.2f}"
            print(f"  {row_str} | {last_str}")
        print("-" * (len(matrix[0]) * 10 + 2))

    # [정사각] L, U 같은 정사각행렬 출력용
    def print_square_matrix(self, matrix, title="Matrix"):
        print(f"\n[ {title} ]")
        print("-" * (len(matrix[0]) * 10 + 2))
        for row in matrix:
            row_str = "".join(f"{val:8.2f}" for val in row)
            print(f"  {row_str}")
        print("-" * (len(matrix[0]) * 10 + 2))

    # 가우스-조단 소거 (RREF)
    def gauss_jordan_elimination(self, A, b):
        n = len(A)
        m = len(A[0])
        M = [A[i] + [b[i]] for i in range(n)]

        pivot_row = 0
        pivots = []

        for col in range(m):
            if pivot_row >= n:
                break

            # 피벗 선택 (부분 피벗팅)
            max_row = pivot_row
            for i in range(pivot_row + 1, n):
                if abs(M[i][col]) > abs(M[max_row][col]):
                    max_row = i

            if abs(M[max_row][col]) < self.epsilon:
                continue

            # 행 교환
            M[pivot_row], M[max_row] = M[max_row], M[pivot_row]

            # 피벗을 1로
            pivot_val = M[pivot_row][col]
            for j in range(col, m + 1):
                M[pivot_row][j] /= pivot_val

            # 위/아래를 0으로 (가우스-조단)
            for i in range(n):
                if i != pivot_row:
                    factor = M[i][col]
                    if abs(factor) > self.epsilon:
                        for j in range(col, m + 1):
                            M[i][j] -= factor * M[pivot_row][j]

            pivots.append(col)
            pivot_row += 1

        return M, pivots, m

    # LU 분해 (Doolittle, pivot 없음)
    def lu_decomposition(self, A):
        n = len(A)
        L = [[0.0] * n for _ in range(n)]
        U = [[0.0] * n for _ in range(n)]

        for i in range(n):
            # U의 i행
            for k in range(i, n):
                s = 0.0
                for j in range(i):
                    s += L[i][j] * U[j][k]
                U[i][k] = A[i][k] - s

            # L의 i열
            if abs(U[i][i]) < self.epsilon:
                raise ValueError("LU 분해 실패: 0 피벗 발생")

            L[i][i] = 1.0
            for k in range(i + 1, n):
                s = 0.0
                for j in range(i):
                    s += L[k][j] * U[j][i]
                L[k][i] = (A[k][i] - s) / U[i][i]

        return L, U

    # 전진대입 (Ly = b)
    def forward_substitution(self, L, b):
        n = len(L)
        y = [0.0] * n
        for i in range(n):
            s = 0.0
            for j in range(i):
                s += L[i][j] * y[j]
            y[i] = b[i] - s
        return y

    # 후진대입 (Ux = y)
    def back_substitution(self, U, y):
        n = len(U)
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = 0.0
            for j in range(i + 1, n):
                s += U[i][j] * x[j]
            if abs(U[i][i]) < self.epsilon:
                raise ValueError("후진대입 실패: 0 피벗 발생")
            x[i] = (y[i] - s) / U[i][i]
        return x

    # 전체 solve:
    #  리턴값: 1(해 없음) / 2(무수히 많음) / 3(유일해)
    def solve(self, A, b):
        n = len(A)

        # 1. 원본 출력
        original_M = [A[i] + [b[i]] for i in range(n)]
        self.print_matrix(original_M, "원본 (A | b)")

        # 2. 가우스-조단
        M, pivots, num_vars = self.gauss_jordan_elimination(A, b)

        # 3. RREF 출력
        self.print_matrix(M, "기약 행 사다리꼴 (RREF)")

        # 4. 해 판별

        # 4-1. 해 없음: (0 ... 0 | c, c ≠ 0)
        for i in range(len(M)):
            all_zeros = True
            for j in range(num_vars):
                if abs(M[i][j]) > self.epsilon:
                    all_zeros = False
                    break
            if all_zeros and abs(M[i][num_vars]) > self.epsilon:
                print("  >> [결과] 해가 없음")
                print("  >> [코드] 1")
                return 1

        # 4-2. 유일해 (피벗 개수 == 변수 개수)
        if len(pivots) == num_vars:
            print("  >> [결과] 유일한 해 (코드 3)")

            # LU 분해 + L, U, 해 출력
            try:
                L, U = self.lu_decomposition(A)
            except ValueError as e:
                print(f"  >> LU 분해 중 오류: {e}")
                # LU가 안 되면 RREF에서 해만 출력
                x_rref = [0.0] * num_vars
                for i in range(len(pivots)):
                    x_rref[pivots[i]] = M[i][num_vars]
                print("\n  [RREF에서 얻은 해]")
                for i, val in enumerate(x_rref):
                    print(f"     x{i+1} = {val:.6f}")
                print("  >> [코드] 3")
                return 3

            self.print_square_matrix(L, "L")
            self.print_square_matrix(U, "U")

            y = self.forward_substitution(L, b)
            x = self.back_substitution(U, y)

            print("\n  [LU 분해를 이용한 해]")
            for i, val in enumerate(x):
                print(f"     x{i+1} = {val:.6f}")
            print("  >> [코드] 3")
            return 3

        # 4-3. 무수히 많은 해
        print("  >> [결과] 해가 무수히 많음 (코드 2)")
        print("-" * 40)

        free_vars = [j for j in range(num_vars) if j not in pivots]

        # 자유 변수 이름 할당
        param_chars = ['t', 's', 'u', 'v']
        free_var_map = {}
        for idx, f_col in enumerate(free_vars):
            if idx < len(param_chars):
                free_var_map[f_col] = param_chars[idx]
            else:
                free_var_map[f_col] = f"t{idx}"

        print("\n     [일반해 표현]")

        # 피벗 변수에 대한 식
        for i in range(len(pivots)):
            p_row = i
            p_col = pivots[i]
            constant = M[p_row][num_vars]

            rhs_parts = []

            # 상수항
            if abs(constant) > self.epsilon:
                rhs_parts.append(f"{constant:.2f}")
            elif not free_vars and abs(constant) < self.epsilon:
                rhs_parts.append("0.00")

            # 자유 변수 항 (이항)
            for f_col in free_vars:
                if f_col > p_col:
                    coeff = M[p_row][f_col]
                    if abs(coeff) > self.epsilon:
                        val = -coeff
                        sign = " + " if val > 0 else " - "
                        if not rhs_parts:
                            sign = "" if val > 0 else "-"

                        abs_val = abs(val)

                        if abs(abs_val - 1.0) < self.epsilon:
                            term = f"{sign}{free_var_map[f_col]}"
                        else:
                            term = f"{sign}{abs_val:.2f}*{free_var_map[f_col]}"

                        if rhs_parts and val > 0:
                            term = f" + {term.lstrip('+ ')}"
                        elif rhs_parts and val < 0:
                            term = f" - {term.lstrip('- ')}"

                        rhs_parts.append(term)

            equation = "".join(rhs_parts)
            if not equation:
                equation = "0.00"

            print(f"     x{p_col+1} = {equation}")

        used_params = [free_var_map[k] for k in free_vars]
        print(" ")
        print(f"     [자유 변수: {', '.join(used_params)}]")
        print("  >> [코드] 2")
        return 2


if __name__ == "__main__":
    solver = LinearSystemSolver()

    # ---- 입력 형식 ----
    # 첫 줄: 방정식 개수 n, 미지수 개수 m
    # 다음 n줄: 계수 m개와 상수항 1개, 총 m+1개의 실수
    #
    # 예)
    # 3 3
    # 1  1  1  6
    # 1 -1  1  2
    # 1  2 -1  2
    #
    #  -> 3개의 방정식, 3개의 미지수인 연립방정식

    print("연립방정식의 개수 n과 미지수의 개수 m을 입력하세요 (예: 3 3):")
    line = sys.stdin.readline().strip()
    while line == "":
        line = sys.stdin.readline().strip()
    n, m = map(int, line.split())

    A = []
    b = []

    print(f"{n}개의 방정식을 입력하세요.")
    print(f"각 줄마다 계수 {m}개와 상수항 1개를 공백으로 구분해서 입력 (예: 1 1 1 6):")

    for i in range(n):
        while True:
            row_line = sys.stdin.readline().strip()
            if not row_line:
                continue
            parts = row_line.split()
            if len(parts) != m + 1:
                print(f"  -> 계수 {m}개 + 상수 1개, 총 {m+1}개를 입력해야 합니다. 다시 입력:")
                continue
            nums = list(map(float, parts))
            A.append(nums[:m])
            b.append(nums[m])
            break

    code = solver.solve(A, b)

    print("\n[요약]")
    print(f"  분류 코드 = {code}")
    print("  (1: 해 없음, 2: 무수히 많음, 3: 유일한 해)")
