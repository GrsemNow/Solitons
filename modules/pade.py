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

def exp(a, n):
    return np.array([a**k / factorial(k) for k in range(n)])

def phi_square(u, n, v, alpha, N):
    f = np.zeros(N+1)
    
    for k in range(len(u)):
        power = n + 2*k
        if power > N:
            break
        f[power] = u[k]

    h = -f[:]
    h[0] = v

    phi = np.array([conv(h, exp(alpha, N+1), k) for k in range(N+1)])

    return np.array([conv(phi, phi, k) for k in range(len(phi))])

def psi_square(w, n, beta, N):
    a = np.zeros(N + 1)

    for k in range(len(w)):
        power = 2 + 2*k
        if power > N:
            break
        a[power] = w[k]

    g = -a.copy()
    g[0] = n

    psi = np.array([conv(g, exp(beta, N+1), k) for k in range(N + 1)])

    return np.array([conv(psi, psi, k) for k in range(N + 1)])

def vortex_fnc(r, p_phi_sq, q_phi_sq, p_psi_sq, q_psi_sq, v, n, alpha, beta):
    Phi = sum(p_phi_sq[k] * r**k for k in range(len(p_phi_sq))) / sum(q_phi_sq[k] * r**k for i in range(len(q_phi_sq)))

    Psi = sum(p_psi_sq[k] * r**k for k in range(len(p_psi_sq))) / sum(q_psi_sq[k] * r**k for i in range(len(q_psi_sq)))

    f = v - np.exp(-alpha * r) * np.sqrt(Phi)
    a = n - np.exp(-beta * r) * np.sqrt(Psi)

    return f, a

