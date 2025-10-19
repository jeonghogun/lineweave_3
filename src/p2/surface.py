import numpy as np

def C_lemniscate(t, a):
    st, ct = np.sin(t), np.cos(t)
    denom = 1.0 + st*st
    x = a * ct / denom
    y = a * (st*ct) / denom
    return np.stack([x,y], axis=-1)  # (...,2)

def z_profile(t, b, kappa):
    return b * np.tanh(kappa * np.sin(t))

def parallel_transport_frame(t, a):
    # C'(t) 정규화 → τ, 2D 법선 n = R90(τ)
    eps = 1e-5
    p1 = C_lemniscate(t+eps, a)
    p0 = C_lemniscate(t-eps, a)
    tau = p1 - p0
    tau /= (np.linalg.norm(tau, axis=-1, keepdims=True) + 1e-12)
    n = np.stack([-tau[...,1], tau[...,0]], axis=-1)
    return tau, n

def curvature_dir(t, a, eps=1e-4):
    """곡률 방향 보정 항: c(t) = dτ/dt / ||dτ/dt||"""
    tau_p, _ = parallel_transport_frame((t+eps)%(2*np.pi), a)
    tau_m, _ = parallel_transport_frame((t-eps)%(2*np.pi), a)
    dtau = (tau_p - tau_m)/(2*eps)
    nrm = np.linalg.norm(dtau, axis=-1, keepdims=True) + 1e-12
    return dtau/nrm  # c(t)

def b_dir_phi(t, a, lam=0.0, phi0=0.0, phi1=0.0, phi2=0.0):
    """각도 왜곡 흡수를 위한 b-방향: b_φ(t)"""
    tau, n = parallel_transport_frame(t, a)
    phi = phi0 + phi1*np.sin(t) + phi2*np.cos(t)
    
    # 베이스 혼합(기존 lam) 후 회전 적용
    b0 = n + lam * tau
    # 정규화
    b0 = b0 / (np.linalg.norm(b0, axis=-1, keepdims=True)+1e-12)
    
    # 회전된 방향(τ,n 기저에서 각도 이동)
    # τ,n은 직교이므로 회전 기저 재구성
    b = np.cos(phi)[...,None]*n + np.sin(phi)[...,None]*tau
    
    # 혼합: b와 b0를 소량 블렌딩하고 정규화(안정성)
    b = b + 0.0*b0
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True)+1e-12)
    return b

def ruled_surface(t, s, a, b, kappa, lam, w, mu=0.0, gamma=1.0, delta=0.0,
                  phi0=0.0, phi1=0.0, phi2=0.0):
    """확장된 ruled surface: 각도 왜곡 흡수 + 곡률 보정 + z 재스케일/바이어스"""
    # 1D 입력 처리
    if t.ndim == 1 and s.ndim == 1:
        # 브로드캐스팅으로 처리
        t = t[:, None] if t.ndim == 1 else t
        s = s[None, :] if s.ndim == 1 else s
        tt, ss = np.meshgrid(t.flatten(), s.flatten(), indexing="xy")
    else:
        tt, ss = t, s
    
    C = C_lemniscate(tt, a)
    bdir = b_dir_phi(tt, a, lam, phi0, phi1, phi2)
    cdir = curvature_dir(tt, a)
    
    # 확장된 오프셋: sb_φ(t) + μs²c(t)
    off = ss[..., None] * bdir + (mu * (ss**2))[..., None] * cdir
    X = C[...,0] + off[...,0]
    Y = C[...,1] + off[...,1]
    
    # z 재스케일+바이어스: γb·tanh(κsin(t)) + δ
    Z = gamma * z_profile(tt, b, kappa) + delta
    return X, Y, Z

# 매개변수 재정의 함수들
def psi_t(t, a1=0.0, b1=0.0, a2=0.0, b2=0.0):
    """t 매개변수 변환: t' = ψ(t) = t + Σ αₖsin(kt) + βₖcos(kt)"""
    tt = t + a1*np.sin(t) + b1*np.cos(t) + a2*np.sin(2*t) + b2*np.cos(2*t)
    return (tt % (2*np.pi))

def chi_s(s, eta3=0.0, w=0.6):
    """s 매개변수 변환: s' = χ(s) = s + η₃s³"""
    ss = s + eta3*(s**3)
    return np.clip(ss, -w/2, w/2)

def ruled_surface_reparam(t, s, params):
    """재매개변수화된 ruled surface: S(ψ(t), χ(s))"""
    # params: dict 포함(a,b,kappa,lam,w,mu,gamma,delta,phi0,phi1,phi2,a1,b1,a2,b2,eta3)
    t2 = psi_t(t, params["a1"], params["b1"], params["a2"], params["b2"])
    s2 = chi_s(s, params["eta3"], params["w"])
    return ruled_surface(t2, s2,
        params["a"], params["b"], params["kappa"], params["lam"], params["w"],
        params["mu"], params["gamma"], params["delta"],
        params["phi0"], params["phi1"], params["phi2"])

def jacobian_metrics(t, s, a, b, kappa, lam, w, mu=0.0, gamma=1.0, delta=0.0,
                      phi0=0.0, phi1=0.0, phi2=0.0):
    # 간단한 격자 생성
    tt, ss = np.meshgrid(t, s, indexing="xy")
    X,Y,Z = ruled_surface(t, s, a, b, kappa, lam, w, mu, gamma, delta, phi0, phi1, phi2)
    
    # 수치적 미분
    dt = t[1] - t[0] if len(t) > 1 else 0.1
    ds = s[1] - s[0] if len(s) > 1 else 0.1
    
    dXdT, dXdS = np.gradient(X, dt, ds, edge_order=2)
    dYdT, dYdS = np.gradient(Y, dt, ds, edge_order=2)
    dZdT, dZdS = np.gradient(Z, dt, ds, edge_order=2)
    
    Jt = np.stack([dXdT, dYdT, dZdT], axis=-1)
    Js = np.stack([dXdS, dYdS, dZdS], axis=-1)
    area = np.linalg.norm(np.cross(Jt, Js), axis=-1)  # det of 2D→3D
    detJ_mean = float(np.mean(area))
    # Lipschitz: 95퍼센타일의 ‖Jt‖_F+‖Js‖_F
    L = float(np.percentile(np.sqrt(np.sum(Jt**2,axis=-1))+np.sqrt(np.sum(Js**2,axis=-1)), 95))
    area_dist = float(np.mean(area/(np.median(area)+1e-12)))
    return detJ_mean, L, area_dist
