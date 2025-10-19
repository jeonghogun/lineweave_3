import numpy as np
from scipy.optimize import minimize_scalar
from .surface import C_lemniscate, b_dir_phi, z_profile, ruled_surface, ruled_surface_reparam, psi_t, chi_s

def _proj_s(xy, t, a, lam, w, phi0, phi1, phi2):
    """s 투영 계산 - 폐형식 (각도 왜곡 흡수)"""
    C = C_lemniscate(t, a)
    b = b_dir_phi(t, a, lam, phi0, phi1, phi2)
    d = xy - C
    num = np.einsum("ij,ij->i", d, b)
    den = np.einsum("ij,ij->i", b, b) + 1e-12
    s = np.clip(num / den, -w/2, w/2)
    return s, C, b

def _t_init_from_z(xyz, b_scale, kappa):
    """z-역함수 초기화: z = b*tanh(κ*sin(t)) ⇒ sin(t) = (1/κ)*artanh(z/b)"""
    z = np.clip(xyz[:,2] / (b_scale + 1e-12), -0.999, 0.999)
    s = np.clip(np.arctanh(z) / (kappa + 1e-12), -1.0, 1.0)
    t1 = np.arcsin(s) % (2*np.pi)
    t2 = (np.pi - np.arcsin(s)) % (2*np.pi)
    return t1, t2

def _phi(t, xy, z, a, b_scale, kappa, lam, w, beta, phi0, phi1, phi2):
    """목적함수: φ(t) = ||Δxy - s(t)b_φ(t)||² + β(z - z(t))²"""
    t = np.atleast_1d(t)
    s, C, b = _proj_s(xy, t, a, lam, w, phi0, phi1, phi2)
    rxy = (xy - C) - s[:,None]*b
    rz  = z - z_profile(t, b_scale, kappa)
    return np.einsum("ij,ij->i", rxy, rxy) + beta*rz*rz

def _minimize_t_per_sample(xyz, a, b_scale, kappa, lam, w, beta, phi0, phi1, phi2):
    """샘플 독립 1D 최소화 - 브렌트 방법 (각도 왜곡 흡수)"""
    xy, z = xyz[:,:2], xyz[:,2]
    t1, t2 = _t_init_from_z(xyz, b_scale, kappa)
    # 후보 초기 t: {t1,t2, atan2 기반}
    t0 = (np.arctan2(xy[:,1], xy[:,0]) + 2*np.pi) % (2*np.pi)
    cand = np.stack([t1, t2, t0], axis=1)

    # 브렌트: 각 샘플 독립. 구간은 [cand_k - π/4, cand_k + π/4] 중 최적 구간 선택.
    t_opt = np.empty(len(xyz), dtype=float)
    for i in range(len(xyz)):
        best_v, best_t = np.inf, cand[i,0]
        for c in cand[i]:
            lo, hi = (c - np.pi/4)%(2*np.pi), (c + np.pi/4)%(2*np.pi)
            # 구간 래핑 처리
            if lo < hi:
                res = minimize_scalar(lambda tt: _phi(tt, xy[i:i+1], z[i:i+1], a,b_scale,kappa,lam,w,beta,phi0,phi1,phi2)[0],
                                      bounds=(lo, hi), method="bounded")
            else:
                # 래핑되면 두 구간 평가
                r1 = minimize_scalar(lambda tt: _phi(tt, xy[i:i+1], z[i:i+1], a,b_scale,kappa,lam,w,beta,phi0,phi1,phi2)[0],
                                     bounds=(0, hi), method="bounded")
                r2 = minimize_scalar(lambda tt: _phi(tt, xy[i:i+1], z[i:i+1], a,b_scale,kappa,lam,w,beta,phi0,phi1,phi2)[0],
                                     bounds=(lo, 2*np.pi), method="bounded")
                res = r1 if r1.fun < r2.fun else r2
            if res.fun < best_v:
                best_v, best_t = res.fun, res.x
        t_opt[i] = best_t % (2*np.pi)

    s_opt, _, _ = _proj_s(xy, t_opt, a, lam, w, phi0, phi1, phi2)
    return np.stack([t_opt, s_opt], axis=1)

def x3d_to_ts(xyz, a, b_scale, kappa, lam, w, mode="strict", beta=8.0, mu=0.0, gamma=1.0, delta=0.0,
              phi0=0.0, phi1=0.0, phi2=0.0):
    """P2-CP 패치: 빠르고 정확한 역매핑 (각도 왜곡 흡수)"""
    ts = _minimize_t_per_sample(xyz, a, b_scale, kappa, lam, w, beta, phi0, phi1, phi2)
    
    # 상위 0.1%만 간단 폴리시(2×2 LM 3회 내)
    Xp, Yp, Zp = ruled_surface(ts[:,0], ts[:,1], a, b_scale, kappa, lam, w, mu, gamma, delta, phi0, phi1, phi2)
    err = np.sqrt((Xp-xyz[:,0])**2 + (Yp-xyz[:,1])**2 + (Zp-xyz[:,2])**2)
    thr = np.percentile(err, 99.9)
    bad = np.where(err > thr)[0]
    
    if bad.size:
        # 소수만 개선: 작은 스텝의 2×2 GN 한두 번
        for i in bad:
            t, s = ts[i]
            for _ in range(2):
                # 수치 근사 GN(작은 eps): 메모리 부담 없음
                eps = 1e-4
                def E(tt, ss):
                    X,Y,Z = ruled_surface(np.array([tt]), np.array([ss]), a,b_scale,kappa,lam,w,mu,gamma,delta,phi0,phi1,phi2)
                    return ((X[0]-xyz[i,0])**2 + (Y[0]-xyz[i,1])**2 + beta*(Z[0]-xyz[i,2])**2)
                E0 = E(t,s)
                Etp, Etm = E(t+eps,s), E(t-eps,s)
                Esp, Esm = E(t,s+eps), E(t,s-eps)
                dEt = (Etp-Etm)/(2*eps); dEs = (Esp-Esm)/(2*eps)
                d2t = (Etp - 2*E0 + Etm)/(eps*eps)
                d2s = (Esp - 2*E0 + Esm)/(eps*eps)
                # 대각 근사(교차항 무시): 안정성 우선
                dt = -dEt / (d2t + 1e-9)
                ds = -dEs / (d2s + 1e-9)
                t = (t + np.clip(dt, -0.1, 0.1)) % (2*np.pi)
                s = np.clip(s + np.clip(ds, -0.1, 0.1), -w/2, w/2)
            ts[i, 0] = t
            ts[i, 1] = s

    # 최종 오차
    Xp, Yp, Zp = ruled_surface(ts[:,0], ts[:,1], a, b_scale, kappa, lam, w, mu, gamma, delta, phi0, phi1, phi2)
    inv_err = float(np.mean(np.sqrt((Xp-xyz[:,0])**2 + (Yp-xyz[:,1])**2 + (Zp-xyz[:,2])**2)))
    return ts, inv_err

def ts_to_xyz(ts, a, b_scale, kappa, lam, w, mu=0.0, gamma=1.0, delta=0.0, phi0=0.0, phi1=0.0, phi2=0.0):
    t, s = ts[:,0], ts[:,1]
    X,Y,Z = ruled_surface(t, s, a, b_scale, kappa, lam, w, mu, gamma, delta, phi0, phi1, phi2)
    return np.stack([X,Y,Z], axis=1)

# 재매개변수화된 함수들
def _proj_s_reparam(xy, t, P):
    """s'에 대해 폐형식 투영. b는 t'에서 계산."""
    t2 = psi_t(t, P["a1"], P["b1"], P["a2"], P["b2"])
    C = C_lemniscate(t2, P["a"])
    b = b_dir_phi(t2, P["a"], P["lam"], P["phi0"], P["phi1"], P["phi2"])
    d = xy - C
    num = np.sum(d * b, axis=-1)
    den = np.sum(b * b, axis=-1) + 1e-12
    s_prime = np.clip(num/den, -P["w"]/2, P["w"]/2)
    
    # 역χ: s = χ^{-1}(s'), 근사로 한 번의 뉴턴
    s = s_prime.copy()
    for _ in range(2):
        f  = chi_s(s, P["eta3"], P["w"]) - s_prime
        df = 1.0 + 3*P["eta3"]*(s**2)
        s -= np.clip(f / (df+1e-12), -0.2, 0.2)
    return np.clip(s, -P["w"]/2, P["w"]/2), C, b

def _phi_reparam(t, xy, z, P, beta):
    """재매개변수화된 목적함수"""
    s, C, b = _proj_s_reparam(xy, t, P)
    t2 = psi_t(t, P["a1"], P["b1"], P["a2"], P["b2"])
    rxy = (xy - C) - s[:,None]*b
    rz  = z - (P["gamma"]*z_profile(t2, P["b"], P["kappa"]) + P["delta"])
    return np.sum(rxy * rxy, axis=-1) + beta*rz*rz

def x3d_to_ts_reparam(xyz, **P):
    """재매개변수화된 P2-CP 역매핑"""
    xy, z = xyz[:,:2], xyz[:,2]
    
    # z-분기 초기화
    zt = np.clip(z/(P["gamma"]*P["b"]+1e-12), -0.999, 0.999)
    s1 = np.clip(np.arctanh(zt)/(P["kappa"]+1e-12), -1, 1)
    t1 = (np.arcsin(s1))%(2*np.pi); t2 = (np.pi - np.arcsin(s1))%(2*np.pi)
    t0 = (np.arctan2(xy[:,1], xy[:,0]) + 2*np.pi)%(2*np.pi)
    seeds = np.stack([t1,t2,t0], 1)

    t_opt = np.empty(len(xyz))
    for i in range(len(xyz)):
        best_v, best_t = 1e18, seeds[i,0]
        for c in seeds[i]:
            lo, hi = (c-np.pi/3)%(2*np.pi), (c+np.pi/3)%(2*np.pi)
            f = lambda tt: _phi_reparam(tt, xy[i:i+1], z[i:i+1], P, beta=8.0)[0]
            if lo < hi:
                r = minimize_scalar(f, bounds=(lo,hi), method="bounded")
            else:
                r1 = minimize_scalar(f, bounds=(0,hi), method="bounded")
                r2 = minimize_scalar(f, bounds=(lo,2*np.pi), method="bounded")
                r = r1 if r1.fun < r2.fun else r2
            if r.fun < best_v: best_v, best_t = r.fun, r.x
        t_opt[i] = best_t%(2*np.pi)
    
    s_opt, _, _ = _proj_s_reparam(xy, t_opt, P)
    
    # 최종 오차
    X,Y,Z = ruled_surface_reparam(t_opt, s_opt, P)
    inv_err = float(np.mean(np.sqrt((X-xyz[:,0])**2 + (Y-xyz[:,1])**2 + (Z-xyz[:,2])**2)))
    return np.stack([t_opt,s_opt], 1), inv_err