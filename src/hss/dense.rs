//! Pure-CPU rectangular `f64` dense matrix algebra and rank-revealing / orthogonal
//! factorizations (Householder RRQR, ID, QL, LQ, and pivoted LU) for `calder::hss`.

/// Row-major dense matrix of `f64`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DenseMat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl DenseMat {
    #[inline]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_raw(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(data.len(), rows * cols, "DenseMat size mismatch");
        Self { rows, cols, data }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] = v;
    }

    #[inline]
    pub fn add_at(&mut self, r: usize, c: usize, v: f64) {
        self.data[r * self.cols + c] += v;
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            for (c, &val) in row.iter().enumerate() {
                out.data[c * self.rows + r] = val;
            }
        }
        out
    }

    pub fn frobenius_norm_sq(&self) -> f64 {
        self.data.iter().map(|&x| x * x).sum()
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.frobenius_norm_sq().sqrt()
    }

    /// Standard matrix product `self * rhs`.
    pub fn gemm(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows, "gemm dimension mismatch");
        let mut out = Self::zeros(self.rows, rhs.cols);
        if self.rows == 0 || self.cols == 0 || rhs.cols == 0 {
            return out;
        }
        for i in 0..self.rows {
            let a_row = &self.data[i * self.cols..(i + 1) * self.cols];
            let c_row = &mut out.data[i * rhs.cols..(i + 1) * rhs.cols];
            for (k, &aik) in a_row.iter().enumerate() {
                if aik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * rhs.cols..(k + 1) * rhs.cols];
                for (cj, &bkj) in c_row.iter_mut().zip(b_row.iter()) {
                    *cj += aik * bkj;
                }
            }
        }
        out
    }

    /// Matrix product `self^T * rhs`.
    pub fn gemm_at_b(&self, rhs: &Self) -> Self {
        assert_eq!(self.rows, rhs.rows, "gemm_at_b dimension mismatch");
        let mut out = Self::zeros(self.cols, rhs.cols);
        if self.rows == 0 || self.cols == 0 || rhs.cols == 0 {
            return out;
        }
        for k in 0..self.rows {
            let a_row = &self.data[k * self.cols..(k + 1) * self.cols];
            let b_row = &rhs.data[k * rhs.cols..(k + 1) * rhs.cols];
            for (i, &aki) in a_row.iter().enumerate() {
                if aki == 0.0 {
                    continue;
                }
                let c_row = &mut out.data[i * rhs.cols..(i + 1) * rhs.cols];
                for (cj, &bkj) in c_row.iter_mut().zip(b_row.iter()) {
                    *cj += aki * bkj;
                }
            }
        }
        out
    }

    /// Matrix product `self * rhs^T`.
    pub fn gemm_a_bt(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.cols, "gemm_a_bt dimension mismatch");
        let mut out = Self::zeros(self.rows, rhs.rows);
        if self.rows == 0 || self.cols == 0 || rhs.rows == 0 {
            return out;
        }
        for i in 0..self.rows {
            let a_row = &self.data[i * self.cols..(i + 1) * self.cols];
            for j in 0..rhs.rows {
                let b_row = &rhs.data[j * rhs.cols..(j + 1) * rhs.cols];
                let mut s = 0.0;
                for (&aik, &bjk) in a_row.iter().zip(b_row.iter()) {
                    s += aik * bjk;
                }
                out.data[i * rhs.rows + j] = s;
            }
        }
        out
    }

    /// Matrix-vector product `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.cols, x.len(), "matvec length mismatch");
        let mut y = vec![0.0; self.rows];
        if self.cols == 0 {
            return y;
        }
        for (i, yi) in y.iter_mut().enumerate() {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            let mut s = 0.0;
            for (&a, &xv) in row.iter().zip(x.iter()) {
                s += a * xv;
            }
            *yi = s;
        }
        y
    }

    /// Transposed matrix-vector product `self^T * x`.
    pub fn matvec_t(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.rows, x.len(), "matvec_t length mismatch");
        let mut y = vec![0.0; self.cols];
        if self.cols == 0 {
            return y;
        }
        for (i, &xi) in x.iter().enumerate() {
            if xi == 0.0 {
                continue;
            }
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            for (yj, &aij) in y.iter_mut().zip(row.iter()) {
                *yj += aij * xi;
            }
        }
        y
    }

    pub fn add(&self, rhs: &Self) -> Self {
        assert_eq!(self.rows, rhs.rows);
        assert_eq!(self.cols, rhs.cols);
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Self {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        assert_eq!(self.rows, rhs.rows);
        assert_eq!(self.cols, rhs.cols);
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Self {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    pub fn row_slice(&self, row_start: usize, row_end: usize) -> Self {
        let nr = row_end - row_start;
        let data = self.data[row_start * self.cols..row_end * self.cols].to_vec();
        Self {
            rows: nr,
            cols: self.cols,
            data,
        }
    }

    pub fn col_slice(&self, col_start: usize, col_end: usize) -> Self {
        let nc = col_end - col_start;
        let mut out = Self::zeros(self.rows, nc);
        for r in 0..self.rows {
            let src = &self.data[r * self.cols + col_start..r * self.cols + col_end];
            out.data[r * nc..(r + 1) * nc].copy_from_slice(src);
        }
        out
    }

    pub fn submatrix(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Self {
        let nr = r1 - r0;
        let nc = c1 - c0;
        let mut out = Self::zeros(nr, nc);
        for r in 0..nr {
            let src = &self.data[(r0 + r) * self.cols + c0..(r0 + r) * self.cols + c1];
            out.data[r * nc..(r + 1) * nc].copy_from_slice(src);
        }
        out
    }

    pub fn vstack(blocks: &[&Self]) -> Self {
        if blocks.is_empty() {
            return Self::zeros(0, 0);
        }
        let cols = blocks[0].cols;
        let mut total_rows = 0;
        for b in blocks {
            assert_eq!(b.cols, cols, "vstack column mismatch");
            total_rows += b.rows;
        }
        let mut data = Vec::with_capacity(total_rows * cols);
        for b in blocks {
            data.extend_from_slice(&b.data);
        }
        Self {
            rows: total_rows,
            cols,
            data,
        }
    }

    pub fn hstack(blocks: &[&Self]) -> Self {
        if blocks.is_empty() {
            return Self::zeros(0, 0);
        }
        let rows = blocks[0].rows;
        let mut total_cols = 0;
        for b in blocks {
            assert_eq!(b.rows, rows, "hstack row mismatch");
            total_cols += b.cols;
        }
        let mut out = Self::zeros(rows, total_cols);
        let mut c_off = 0;
        for b in blocks {
            for r in 0..rows {
                let dst = &mut out.data[r * total_cols + c_off..r * total_cols + c_off + b.cols];
                let src = &b.data[r * b.cols..(r + 1) * b.cols];
                dst.copy_from_slice(src);
            }
            c_off += b.cols;
        }
        out
    }

    /// Assemble `[ [a11, a12], [a21, a22] ]`.
    pub fn block_2x2(a11: &Self, a12: &Self, a21: &Self, a22: &Self) -> Self {
        assert_eq!(a11.rows, a12.rows);
        assert_eq!(a21.rows, a22.rows);
        assert_eq!(a11.cols, a21.cols);
        assert_eq!(a12.cols, a22.cols);
        let top = Self::hstack(&[a11, a12]);
        let bot = Self::hstack(&[a21, a22]);
        Self::vstack(&[&top, &bot])
    }
}

/// Apply Householder reflection `H = I - beta * v v^T` on rows `k..m` of matrix `a` (cols `c0..c1`).
fn apply_householder_left(
    a: &mut DenseMat,
    row_start: usize,
    col_start: usize,
    col_end: usize,
    v: &[f64],
    beta: f64,
) {
    if beta == 0.0 {
        return;
    }
    let cols = a.cols;
    let m_sub = a.rows - row_start;
    debug_assert_eq!(v.len(), m_sub);
    for c in col_start..col_end {
        let mut dot = 0.0;
        for (i, &vi) in v.iter().enumerate() {
            dot += vi * a.data[(row_start + i) * cols + c];
        }
        let scale = beta * dot;
        for (i, &vi) in v.iter().enumerate() {
            a.data[(row_start + i) * cols + c] -= scale * vi;
        }
    }
}

/// Internal Householder QR with optional column pivoting.
struct PivotedQrResult {
    q_vecs: Vec<(Vec<f64>, f64)>,
    r_mat: DenseMat,
    perm: Vec<usize>,
    rank: usize,
}

fn rrqr_factor_impl(h: &DenseMat, tol: f64, max_rank: usize, truncate: bool) -> PivotedQrResult {
    let m = h.rows;
    let n = h.cols;
    let mut a = h.clone();
    let mut perm: Vec<usize> = (0..n).collect();
    let limit = m.min(n).min(max_rank);
    let mut q_vecs = Vec::with_capacity(limit);

    if m == 0 || n == 0 || limit == 0 {
        return PivotedQrResult {
            q_vecs,
            r_mat: DenseMat::zeros(0, n),
            perm,
            rank: 0,
        };
    }

    let mut col_norm_sq = vec![0.0; n];
    let mut max_init_sq = 0.0_f64;
    for (j, slot) in col_norm_sq.iter_mut().enumerate() {
        let mut s = 0.0;
        for r in 0..m {
            let v = a.get(r, j);
            s += v * v;
        }
        *slot = s;
        max_init_sq = max_init_sq.max(s);
    }

    if max_init_sq <= 1e-30 {
        return PivotedQrResult {
            q_vecs,
            r_mat: DenseMat::zeros(0, n),
            perm,
            rank: 0,
        };
    }

    let stop_sq = (tol * tol) * max_init_sq;
    let mut rank = 0usize;

    for k in 0..limit {
        let mut best_j = k;
        let mut best_sq = col_norm_sq[k];
        for (j, &csq) in col_norm_sq.iter().enumerate().skip(k + 1) {
            if csq > best_sq {
                best_sq = csq;
                best_j = j;
            }
        }
        if truncate && best_sq <= stop_sq.max(1e-30) {
            break;
        }
        if best_sq <= 1e-32 {
            break;
        }

        if best_j != k {
            for r in 0..m {
                let tmp = a.get(r, k);
                a.set(r, k, a.get(r, best_j));
                a.set(r, best_j, tmp);
            }
            perm.swap(k, best_j);
            col_norm_sq.swap(k, best_j);
        }

        let mut sigma = 0.0;
        for r in k..m {
            let val = a.get(r, k);
            sigma += val * val;
        }
        let norm_x = sigma.sqrt();
        if norm_x <= 1e-16 {
            if truncate {
                break;
            }
            q_vecs.push((vec![0.0; m - k], 0.0));
            rank += 1;
            continue;
        }

        let x0 = a.get(k, k);
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
        let mut v = vec![0.0; m - k];
        v[0] = x0 - alpha;
        for r in (k + 1)..m {
            v[r - k] = a.get(r, k);
        }
        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        let beta = if v_norm_sq > 1e-32 {
            2.0 / v_norm_sq
        } else {
            0.0
        };

        apply_householder_left(&mut a, k, k + 1, n, &v, beta);
        a.set(k, k, alpha);
        for r in (k + 1)..m {
            a.set(r, k, 0.0);
        }

        for (j, slot) in col_norm_sq.iter_mut().enumerate().skip(k + 1) {
            let mut s = 0.0;
            for r in (k + 1)..m {
                let val = a.get(r, j);
                s += val * val;
            }
            *slot = s;
        }

        q_vecs.push((v, beta));
        rank += 1;
    }

    let r_mat = a.row_slice(0, rank);
    PivotedQrResult {
        q_vecs,
        r_mat,
        perm,
        rank,
    }
}

/// Accumulate first `q_cols` columns of orthogonal `Q` (`m × q_cols`) from Householder vectors.
fn materialize_q(m: usize, q_cols: usize, q_vecs: &[(Vec<f64>, f64)]) -> DenseMat {
    let mut q = DenseMat::zeros(m, q_cols);
    for c in 0..q_cols.min(m) {
        q.set(c, c, 1.0);
    }
    for (k, (v, beta)) in q_vecs.iter().enumerate().rev() {
        apply_householder_left(&mut q, k, k, q_cols, v, *beta);
    }
    q
}

/// Rank-revealing column-space compression of `h` (`m × n`):
/// returns `(Q, C)` with orthonormal `Q` (`m × r`) and `C = Q^T H` (`r × n`).
pub fn compress_col_space(h: &DenseMat, tol: f64, max_rank: usize) -> (DenseMat, DenseMat) {
    if h.rows == 0 || h.cols == 0 || max_rank == 0 {
        return (DenseMat::zeros(h.rows, 0), DenseMat::zeros(0, h.cols));
    }
    let res = rrqr_factor_impl(h, tol, max_rank, true);
    if res.rank == 0 {
        return (DenseMat::zeros(h.rows, 0), DenseMat::zeros(0, h.cols));
    }
    let q = materialize_q(h.rows, res.rank, &res.q_vecs);
    let c = q.gemm_at_b(h);
    (q, c)
}

/// Row Interpolative Decomposition of `h` (`m × n`):
/// selects `r` skeleton row indices `skel` and interpolation matrix `U` (`m × r`)
/// such that `U[skel[k], :] = e_k^T` and `H ≈ U * H[skel, :]`.
pub fn id_rows(h: &DenseMat, tol: f64, max_rank: usize) -> (Vec<usize>, DenseMat) {
    let m = h.rows;
    if m == 0 || h.cols == 0 || max_rank == 0 {
        return (Vec::new(), DenseMat::zeros(m, 0));
    }
    let ht = h.transpose();
    let res = rrqr_factor_impl(&ht, tol, max_rank, true);
    let r = res.rank;
    if r == 0 {
        return (Vec::new(), DenseMat::zeros(m, 0));
    }

    let skel = res.perm[..r].to_vec();
    let mut u = DenseMat::zeros(m, r);
    for (k, &row_idx) in skel.iter().enumerate() {
        u.set(row_idx, k, 1.0);
    }

    // Back-substitute R11 * T = R12 so each remaining row is a linear combination of skeleton rows
    for rem_idx in r..m {
        let orig_row = res.perm[rem_idx];
        let mut t_col = vec![0.0; r];
        for i in (0..r).rev() {
            let mut s = res.r_mat.get(i, rem_idx);
            for (j, &tj) in t_col.iter().enumerate().skip(i + 1) {
                s -= res.r_mat.get(i, j) * tj;
            }
            let diag = res.r_mat.get(i, i);
            t_col[i] = if diag.abs() > 1e-15 { s / diag } else { 0.0 };
        }
        for (k, &val) in t_col.iter().enumerate() {
            u.set(orig_row, k, val);
        }
    }

    (skel, u)
}

/// Thin/full QL factorization of `u` (`m × r`, `m >= r`):
/// returns `(Q, U_tilde)` with `Q` (`m × m`) orthogonal and
/// `Q^T * U = [0_{(m-r) × r}; U_tilde]` where `U_tilde` (`r × r`) is lower-triangular-flipped.
pub fn ql_factor(u: &DenseMat) -> (DenseMat, DenseMat) {
    let m = u.rows;
    let r = u.cols;
    assert!(m >= r, "ql_factor requires rows >= cols");
    if r == 0 {
        return (DenseMat::identity(m), DenseMat::zeros(0, 0));
    }

    let mut u_rev = DenseMat::zeros(m, r);
    for i in 0..m {
        for j in 0..r {
            u_rev.set(i, j, u.get(m - 1 - i, j));
        }
    }

    // Unpivoted Householder QR on u_rev
    let mut a = u_rev;
    let mut q_vecs = Vec::with_capacity(r);
    for k in 0..r {
        let mut sigma = 0.0;
        for row in k..m {
            let val = a.get(row, k);
            sigma += val * val;
        }
        let norm_x = sigma.sqrt();
        if norm_x <= 1e-16 {
            q_vecs.push((vec![0.0; m - k], 0.0));
            continue;
        }
        let x0 = a.get(k, k);
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
        let mut v = vec![0.0; m - k];
        v[0] = x0 - alpha;
        for row in (k + 1)..m {
            v[row - k] = a.get(row, k);
        }
        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        let beta = if v_norm_sq > 1e-32 {
            2.0 / v_norm_sq
        } else {
            0.0
        };
        apply_householder_left(&mut a, k, k + 1, r, &v, beta);
        a.set(k, k, alpha);
        for row in (k + 1)..m {
            a.set(row, k, 0.0);
        }
        q_vecs.push((v, beta));
    }

    let q_rev = materialize_q(m, m, &q_vecs);
    let mut q = DenseMat::zeros(m, m);
    for i in 0..m {
        for j in 0..m {
            q.set(i, j, q_rev.get(m - 1 - i, m - 1 - j));
        }
    }
    let mut u_tilde = DenseMat::zeros(r, r);
    for i in 0..r {
        for j in 0..r {
            u_tilde.set(i, j, a.get(r - 1 - i, j));
        }
    }
    (q, u_tilde)
}

/// Full LQ factorization of `a` (`p × m`, `p <= m`):
/// returns `(P, L)` with `P` (`m × m`) orthogonal and `A * P = [L | 0]`
/// where `L` (`p × p`) is lower triangular.
pub fn lq_factor(a: &DenseMat) -> (DenseMat, DenseMat) {
    let p = a.rows;
    let m = a.cols;
    assert!(p <= m, "lq_factor requires rows <= cols");
    if p == 0 {
        return (DenseMat::identity(m), DenseMat::zeros(0, 0));
    }

    let mut at = a.transpose();
    let mut q_vecs = Vec::with_capacity(p);
    for k in 0..p {
        let mut sigma = 0.0;
        for row in k..m {
            let val = at.get(row, k);
            sigma += val * val;
        }
        let norm_x = sigma.sqrt();
        if norm_x <= 1e-16 {
            q_vecs.push((vec![0.0; m - k], 0.0));
            continue;
        }
        let x0 = at.get(k, k);
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
        let mut v = vec![0.0; m - k];
        v[0] = x0 - alpha;
        for row in (k + 1)..m {
            v[row - k] = at.get(row, k);
        }
        let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
        let beta = if v_norm_sq > 1e-32 {
            2.0 / v_norm_sq
        } else {
            0.0
        };
        apply_householder_left(&mut at, k, k + 1, p, &v, beta);
        at.set(k, k, alpha);
        for row in (k + 1)..m {
            at.set(row, k, 0.0);
        }
        q_vecs.push((v, beta));
    }

    let p_mat = materialize_q(m, m, &q_vecs);
    let r = at.row_slice(0, p);
    let l_mat = r.transpose();
    (p_mat, l_mat)
}

/// Forward substitution solving `L * x = rhs` for lower-triangular `L` (`n × n`).
pub fn solve_lower_tri(l: &DenseMat, rhs: &[f64]) -> Vec<f64> {
    let n = l.rows;
    assert_eq!(l.cols, n);
    assert_eq!(rhs.len(), n);
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut s = rhs[i];
        let row = &l.data[i * n..(i + 1) * n];
        for k in 0..i {
            s -= row[k] * x[k];
        }
        let diag = row[i];
        x[i] = if diag.abs() > 1e-15 { s / diag } else { 0.0 };
    }
    x
}

/// Cached partial-pivoted LU factorization for the root block in ULV.
#[derive(Clone, Debug, Default)]
pub struct LuFactor {
    pub n: usize,
    pub lu: DenseMat,
    pub piv: Vec<usize>,
}

impl LuFactor {
    pub fn factor(a: &DenseMat) -> Self {
        let n = a.rows;
        assert_eq!(a.cols, n, "LU requires square matrix");
        let mut lu = a.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let mut piv_row = k;
            let mut piv_val = lu.get(k, k).abs();
            for i in (k + 1)..n {
                let v = lu.get(i, k).abs();
                if v > piv_val {
                    piv_val = v;
                    piv_row = i;
                }
            }
            if piv_row != k {
                for c in 0..n {
                    let tmp = lu.get(k, c);
                    lu.set(k, c, lu.get(piv_row, c));
                    lu.set(piv_row, c, tmp);
                }
                piv.swap(k, piv_row);
            }
            let diag = lu.get(k, k);
            if diag.abs() <= 1e-15 {
                continue;
            }
            for i in (k + 1)..n {
                let f = lu.get(i, k) / diag;
                lu.set(i, k, f);
                for j in (k + 1)..n {
                    let updated = lu.get(i, j) - f * lu.get(k, j);
                    lu.set(i, j, updated);
                }
            }
        }
        Self { n, lu, piv }
    }

    pub fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        assert_eq!(rhs.len(), n);
        if n == 0 {
            return Vec::new();
        }
        let mut x: Vec<f64> = self.piv.iter().map(|&idx| rhs[idx]).collect();
        for i in 0..n {
            for k in 0..i {
                x[i] -= self.lu.get(i, k) * x[k];
            }
        }
        for i in (0..n).rev() {
            for j in (i + 1)..n {
                x[i] -= self.lu.get(i, j) * x[j];
            }
            let diag = self.lu.get(i, i);
            x[i] = if diag.abs() > 1e-15 { x[i] / diag } else { 0.0 };
        }
        x
    }
}

/// Direct partial-pivoted LU solve `A x = b`.
pub fn lu_solve(a: &DenseMat, rhs: &[f64]) -> Vec<f64> {
    LuFactor::factor(a).solve(rhs)
}
