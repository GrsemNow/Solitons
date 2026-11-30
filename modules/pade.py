import numpy as np 
from math import factorial

def coef(coefs, k):
    if k < 0 or k >= len(coefs):
        return 0.0
    return coefs[k]

def conv(a, b, m):
    if m < 0:
        return 0.0    
    return sum(coef(a, j) * coef(b, m-j) for j in range(m+1))

#def zp_conv(a, m, z, p):
#    return coef(a, m-p)

#def der(a, m):
#   return coef(a, m+1) * (m+1)

def pade(coefs, L, M):
    A = np.array([
        [coef(coefs, k-j) for j in range(1, M+1)]
        for k in range(L+1, L+M+1) 
    ])

    b = -np.array([
        coef(coefs, k)
        for k in range(L+1, L+M+1)
    ])

    q = np.concatenate(([1.0], np.linalg.solve(A,b)))

    p = np.array([
        sum(q[j] * coef(coefs, k-j) for j in range(min(k, M)+1))
        for k in range(L+1)
    ])

    return p, q

def vortex_series(params, Cf, Ca, N):
    n = params['n']
    v = params['v']
    e = params['e']
    lam = params['lam']

    u = [Cf]
    w = [Ca]
    u2 = [Cf**2]
    w2 = [Ca**2]

    for m in range(N):
         c_next = (
             conv(w2, u, m-1) + lam/4.0 * conv(u2, u, m-n)
             - lam * v**2 / 4.0 * coef(u, m) - 2 * n * conv(u, w, m)
             ) / (4.0 * (m+1) * (m+n+1))
         
         d_next = e*e * (
             conv(u2, w, m-n) - n * coef(u2, m-n+1)
             ) / (2.0 * (m+1) * (m+2))

         u.append(c_next)
         w.append(d_next)
         u2.append(conv(u,u,m+1))
         w2.append(conv(w,w,m+1))

    return u, w

def exp(a, N):
    return np.array([a**k / factorial(k) for k in range(N+1)])

def binomial(a, x, N):
    coefs = np.zeros(N+1)
    coefs[0] = 1.0

    for k in range(1, N+1):
        coefs[k] = coefs[k-1] * x * (a-k+1) / k

    return coefs


def phi_series(u, n, v, alpha, N):
    f = np.zeros(N+1)
    
    for k in range(len(u)):
        power = n + 2*k
        if power > N:
            break
        f[power] = u[k]

    h = -f
    h[0] = v
    
    exp_coef = exp(alpha, N)
    sqrt_coef = binomial(0.5, alpha, N)
    
    phi_e = np.array([conv(h, exp_coef, k) for k in range(N+1)])
    phi = np.array([conv(phi_e, sqrt_coef, k) for k in range(N+1)])

    return phi

def psi_series(w, n, beta, N):
    a = np.zeros(N + 1)

    for k in range(len(w)):
        power = 2 + 2*k
        if power > N:
            break
        a[power] = w[k]

    g = -a.copy()
    g[0] = n
    
    exp_coef = exp(beta, N)
    sqrt_coef = binomial(-0.5, beta, N)
    
    psi_e = np.array([conv(g, exp_coef, k) for k in range(N+1)])
    psi = np.array([conv(psi_e, sqrt_coef, k) for k in range(N+1)])

    return psi


def vortex_fnc(r, p_phi, q_phi, p_psi, q_psi, v, n, alpha, beta):
    P_phi = sum(p_phi[k] * r**k for k in range(len(p_phi))) 
    Q_phi = sum(q_phi[k] * r**k for k in range(len(q_phi)))
    P_psi = sum(p_psi[k] * r**k for k in range(len(p_psi)))
    Q_psi = sum(q_psi[k] * r**k for k in range(len(q_psi)))
    
    dP_phi = sum(k * p_phi[k] * r**(k-1) for k in range(1, len(p_phi))) 
    dQ_phi = sum(k * q_phi[k] * r**(k-1) for k in range(1, len(q_phi)))
    dP_psi = sum(k * p_psi[k] * r**(k-1) for k in range(1, len(p_psi)))
    dQ_psi = sum(k * q_psi[k] * r**(k-1) for k in range(1, len(q_psi)))

    ddP_phi = sum(k * (k-1) * p_phi[k] * r**(k-2) for k in range(2, len(p_phi))) 
    ddQ_phi = sum(k * (k-1) * q_phi[k] * r**(k-2) for k in range(2, len(q_phi)))
    ddP_psi = sum(k * (k-1) * p_psi[k] * r**(k-2) for k in range(2, len(p_psi)))
    ddQ_psi = sum(k * (k-1) * q_psi[k] * r**(k-2) for k in range(2, len(q_psi)))
    
    g_phi = (
            -alpha 
            - alpha / (2 * (1 + alpha * r)) 
            + dP_phi/P_phi - dQ_phi/Q_phi
    )

    dg_phi = (
            alpha**2 / (2 * (1 + alpha * r)**2)
            + ddP_phi/P_phi - (dP_phi/P_phi)**2
            - ddQ_phi/Q_phi + (dQ_phi/Q_phi)**2
    )
    
    g_psi = (
        -beta
        + beta / (2 * (1 + beta*r))
        + dP_psi/P_psi - dQ_psi/Q_psi
    )

    dg_psi = (
        -beta**2 / (2 * (1 + beta*r)**2)
        + ddP_psi/P_psi - (dP_psi/P_psi)**2
        - ddQ_psi/Q_psi + (dQ_psi/Q_psi)**2
    )

    y_phi = np.exp(-alpha*r) * (P_phi/Q_phi) / np.sqrt(1 + alpha*r)
    y_psi = np.exp(-beta*r) * np.sqrt(1 + beta*r) * (P_psi/Q_psi)

    f = v - y_phi
    a = n - y_psi

    df = -y_phi * g_phi
    da = -y_psi * g_psi

    ddf = -y_phi * (g_phi**2 + dg_phi)
    dda = -y_psi * (g_psi**2 + dg_psi)

    return (f, df, ddf), (a, da, dda)


def res_functional(x, Rf, Ra):
    argument = (Rf**2 + Ra**2) / (1.0-x)**2 
    return np.trapezoid(argument, x)



