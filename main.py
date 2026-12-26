import numpy as np
import matplotlib.pyplot as plt

from modules.config import VORTEX_DEFAULT, make_params
from modules.bps_system import make_bps_rhs, make_bps_init, make_bps_res
from modules.math_methods import integrate, rk4_step, root_search, bisection, newton 
from modules.vortex_system import make_vortex_rhs, make_vortex_init, make_vortex_res
from modules.pade import *

def main_bps(n):
    # ингициализация
    #params = VORTEX_DEFAULT
    rho_grid = np.geomspace(1e-5, 12, 5000)
    params = make_params(n=n, v=1.0, lam=4.0, e=1.0) 
    # создание функции невязки
    res_bps = make_bps_res(params, rho_grid)
    
    # предположение интервала по константам
    C_min = 0.1
    C_max = 2.0 
    
    # Бисекция
    C_bps_1 = root_search(
            f=res_bps, 
            params={"a0":C_min, "b0":C_max},
            method=bisection,
            tol=1e-8,
            max_iter=100)

    print(C_bps_1[0])

    # Ньютон
    C_bps_2 = root_search(
            f=res_bps,
            params={"x0":C_bps_1},
            method=newton,
            tol=1e-8,
            max_iter=100
            )
    print(C_bps_2[0])
    

    # решение с константой
    rhs = make_bps_rhs(params)
    y0 = make_bps_init(params, rho_grid[0], C_bps_2[0])
    sol = integrate(rhs, rho_grid, y0, step_fn=rk4_step)
    
    f_sol = sol[:, 0]
    a_sol = sol[:, 1]
    

    print(params)
    # графики полей
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(rho_grid, f_sol, color="blue", label="f(r})")
    ax.plot(rho_grid, a_sol, color="red", label="a(r)")
    ax.set_title(f"BPS: n={n}, v=1.0")
    ax.legend()
    ax.set_xlabel("r")
    ax.grid()
    
    #plt.show()
    plt.savefig(f'img/bps_graph_n{n}.pdf')
    return C_bps_2



def main_vortex():

    e = 1.0
    v = 1.0
    n = 1
    lam = 6.0

    params = make_params(e=e, v=v, lam=lam, n=n)

    rho_grid = np.geomspace(1e-5, 6, 5000)

    Cf0 = 0.8531751556275924
    Ca0 = 0.5 * e**2 * v**2

    x0 = np.array([Cf0, Ca0])

    res = make_vortex_res(params, rho_grid)

    solution = root_search(
        f=res,
        params={"x0": x0},
        method=newton_damped,
        tol=1e-9,
        max_iter=100
    )

    Cf, Ca = solution

    print("Cf =", Cf)
    print("Ca =", Ca)
    
    rhs = make_vortex_rhs(params)

    y0 = make_vortex_init(
        params,
        rho_grid[0],
        Cf,
        Ca
    )

    sol = integrate(
        rhs,
        rho_grid,
        y0,
        step_fn=rk4_step
    )


    f_sol = sol[:, 0]
    fp_sol = sol[:, 1]

    a_sol = sol[:, 2]
    ap_sol = sol[:, 3]

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(rho_grid, f_sol, color="blue", label="f_sol")
    ax.plot(rho_grid, a_sol, color="red", label="a_sol")
    ax.grid()
    ax.legend()
    plt.savefig('img/vortex_graph.svg')


if __name__ == "__main__":
    par = [1,2,3]
    lst_bps = [f"{a} = {main_bps(a)}" for a in par]

    print('\n'.join(lst_bps))



