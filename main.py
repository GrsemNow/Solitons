import numpy as np
import matplotlib.pyplot as plt

from modules.config import VORTEX_DEFAULT, make_params
from modules.bps_system import make_bps_rhs, make_bps_init, make_bps_res
from modules.math_methods import integrate, rk4_step, root_search, bisection, newton
from modules.vortex_system import make_vortex_rhs, make_vortex_init, make_vortex_res
from modules.pade import *

def main_bps():
    # ингициализация
    params = VORTEX_DEFAULT
    rho_grid = np.linspace(1e-5, 6, 700)
    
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
    

    print(VORTEX_DEFAULT)
    # графики полей
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.plot(rho_grid, f_sol)
    ax1.set_title(r'f($\rho$)')
    ax2.plot(rho_grid, a_sol)
    ax2.set_title(r'a($\rho$)')
    #plt.show()
    plt.savefig('img/bps_graph.svg')


def main():
    # общее решение
    params = make_params(e=1.0, v=1.0, lam=10.0, n=1)
    Cf = 4.13
    Ca = 0.60

    alpha = params['v'] * np.sqrt(params['lam']/2.0)
    beta = params['v'] * np.sqrt(2) * params['e']



if __name__ == "__main__":
    main()
