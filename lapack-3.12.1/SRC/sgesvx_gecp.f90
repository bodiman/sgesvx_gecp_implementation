subroutine sgesvx_gecp(fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, jpiv, &
                    equed, R, C, B, ldb, X, ldx, rcond, ferr, berr, &
                    work, iwork, info)
    implicit none
    !--------------------------------------------------------------------
    ! SGESVX (Fortran 90 free-form version)
    !
    ! Solves A*X = B for general real A (N-by-N) with error bounds,
    ! optional equilibration, and condition estimate. This is a
    ! modernized source-equivalent to the Netlib SGESVX driver.
    !
    ! Arguments
    character(len=1), intent(in)            :: fact, trans
    integer,          intent(in)            :: n, nrhs, lda, ldaf, ldb, ldx
    real,             intent(inout)         :: A(lda, *), AF(ldaf, *)
    integer,          intent(inout)         :: ipiv(*), jpiv(*)
    character(len=1), intent(inout)         :: equed
    real,             intent(inout)         :: R(*), C(*)
    real,             intent(inout)         :: B(ldb, *), X(ldx, *)
    real,             intent(out)           :: rcond
    real,             intent(out)           :: ferr(*), berr(*)
    real,             intent(inout)         :: work(*)      ! size >= max(1,4*N)
    integer,          intent(inout)         :: iwork(*)     ! size >= N
    integer,          intent(out)           :: info
    !
    ! Locals
    logical :: colequ, equil, nofact, notran, rowequ
    character(len=1) :: norm
    integer :: i, j, k, infequ
    real :: amax, anorm, bignum, colcnd, rcmax, rcmin, rowcnd, rpvgrw, smlnum
    !
    ! External functions / subroutines (classic BLAS/LAPACK)
    logical, external :: lsame
    real,    external :: slamch, slange, slantr
    external :: sgecon, sgeequ, sgerfs, sgetf2_cp, sgetrs, slacpy, slaqge, xerbla
    !
    intrinsic :: max, min
    !--------------------------------------------------------------------

    info   = 0
    nofact = lsame(fact, 'N')
    equil  = lsame(fact, 'E')
    notran = lsame(trans, 'N')

    ! Decide if a factorization has been provided
    if (nofact .or. equil) then
        equed  = 'N'
        rowequ = .false.
        colequ = .false.
    else
        rowequ = lsame(equed, 'R') .or. lsame(equed, 'B')
        colequ = lsame(equed, 'C') .or. lsame(equed, 'B')
        smlnum = slamch('S')               ! Safe minimum
        bignum = 1.0e0 / smlnum
    end if

    !---- Validate arguments
    if (.not.nofact .and. .not.equil .and. .not.lsame(fact, 'F')) then
        info = -1
    else if (.not.notran .and. .not.lsame(trans, 'T') .and. .not.lsame(trans, 'C')) then
        info = -2
    else if (n < 0) then
        info = -3
    else if (nrhs < 0) then
        info = -4
    else if (lda < max(1, n)) then
        info = -6
    else if (ldaf < max(1, n)) then
        info = -8
    else if (lsame(fact, 'F') .and. .not.(rowequ .or. colequ .or. lsame(equed, 'N'))) then
        info = -10
    else
        if (lsame(fact, 'F')) then
        smlnum = slamch('S')
        bignum = 1.0e0 / smlnum
        end if
        if (rowequ) then
        rcmin = bignum
        rcmax = 0.0e0
        do j = 1, n
            rcmin = min(rcmin, R(j))
            rcmax = max(rcmax, R(j))
        end do
        if (rcmin <= 0.0e0) then
            info = -11
        else if (n > 0) then
            rowcnd = max(rcmin, smlnum) / min(rcmax, bignum)
        else
            rowcnd = 1.0e0
        end if
        end if
        if (colequ .and. info == 0) then
        rcmin = bignum
        rcmax = 0.0e0
        do j = 1, n
            rcmin = min(rcmin, C(j))
            rcmax = max(rcmax, C(j))
        end do
        if (rcmin <= 0.0e0) then
            info = -12
        else if (n > 0) then
            colcnd = max(rcmin, smlnum) / min(rcmax, bignum)
        else
            colcnd = 1.0e0
        end if
        end if
        if (info == 0) then
        if (ldb < max(1, n)) then
            info = -14
        else if (ldx < max(1, n)) then
            info = -16
        end if
        end if
    end if

    if (info /= 0) then
        call xerbla('SGESVX_GECP', -info)
        return
    end if

    !---- Optional equilibration, not relevant for fact == 'n'
    if (equil) then
        call sgeequ(n, n, A, lda, R, C, rowcnd, colcnd, amax, infequ)
        if (infequ == 0) then
        call slaqge(n, n, A, lda, R, C, rowcnd, colcnd, amax, equed)
        rowequ = lsame(equed, 'R') .or. lsame(equed, 'B')
        colequ = lsame(equed, 'C') .or. lsame(equed, 'B')
        else
        equed  = 'N'
        rowequ = .false.
        colequ = .false.
        end if
    end if

    !---- Scale right-hand side according to equilibration, does nothing if no equilibration provided
    if (notran) then
        if (rowequ) then
        do j = 1, nrhs
            do i = 1, n
            B(i, j) = R(i) * B(i, j)
            end do
        end do
        end if
    else
        if (colequ) then
        do j = 1, nrhs
            do i = 1, n
            B(i, j) = C(i) * B(i, j)
            end do
        end do
        end if
    end if

    !---- Factorization
    if (nofact .or. equil) then
        ! Copy A into AF
        call slacpy('F', n, n, A, lda, AF, ldaf)

        ! Run LU factorization using GECP
        call sgetf2_cp(n, n, AF, ldaf, ipiv, jpiv, info)

        ! Don't need to deal with the non-invertible case
        if (info > 0) then
        ! Rank-deficient: compute reciprocal pivot growth for leading INFO cols
        rpvgrw = slantr('M', 'U', 'N', info, info, AF, ldaf, work)
        if (rpvgrw == 0.0e0) then
            rpvgrw = 1.0e0
        else
            rpvgrw = slange('M', n, info, A, lda, work) / rpvgrw
        end if
        work(1) = rpvgrw
        rcond   = 0.0e0
        return
        end if
    end if

    !---- Matrix norm and reciprocal pivot growth
    if (notran) then
        norm = '1'
    else
        norm = 'I'
    end if
    anorm  = slange(norm, n, n, A, lda, work)
    rpvgrw = slantr('M', 'U', 'N', n, n, AF, ldaf, work)
    if (rpvgrw == 0.0e0) then
        rpvgrw = 1.0e0
    else
        rpvgrw = slange('M', n, n, A, lda, work) / rpvgrw
    end if

    !---- Condition estimate
    call sgecon(norm, n, AF, ldaf, anorm, rcond, work, iwork, info)

    !---- Solve (copy B to X, then triangular solve with complete pivoting)
    call slacpy('F', n, nrhs, B, ldb, X, ldx)
    call sgetrs(trans, n, nrhs, AF, ldaf, ipiv, X, ldx, info)
    
    ! Undo column pivoting
    ! For A*X = B, apply column permutations: X = Q * X
    if (notran) then
        do k = n, 1, -1
            if (jpiv(k) /= k) then
                call sswap(nrhs, X(k,1), ldx, X(jpiv(k),1), ldx)
            end if
        end do
    else
        do k = 1, n
            if (jpiv(k) /= k) then
                call sswap(nrhs, X(k,1), ldx, X(jpiv(k),1), ldx)
            end if
        end do
    end if
 
    !---- Iterative refinement + error bounds
    call sgerfs(trans, n, nrhs, A, lda, AF, ldaf, ipiv, B, ldb, X, ldx, &
                ferr, berr, work, iwork, info)
 
    !---- Undo equilibration on solution and adjust FERR
    if (notran) then
        if (colequ) then
        do j = 1, nrhs
            do i = 1, n
            X(i, j) = C(i) * X(i, j)
            end do
        end do
        do j = 1, nrhs
            ferr(j) = ferr(j) / colcnd
        end do
        end if
    else
        if (rowequ) then
        do j = 1, nrhs
            do i = 1, n
            X(i, j) = R(i) * X(i, j)
            end do
        end do
        do j = 1, nrhs
            ferr(j) = ferr(j) / rowcnd
        end do
        end if
    end if
  
    !---- Report near-singularity
    if (rcond < slamch('E')) then
        info = n + 1
    end if
  
    work(1) = rpvgrw
end subroutine sgesvx_gecp