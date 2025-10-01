!----------------------------------------------
!> \brief Computes coordinates (i, j) of maximum element of square 2d matrix
! Arguments
! m: rows of the matrix (in)
! n: columns of the matrix (in)
! A: the n by n matrix (in)
! start_idx(in): start index of the submatrix
! i: the row coordinate (out)
! j: the column coordinate(out)
!-----------------------------------------------
subroutine isamax_2d(m, n, lda, A, start_idx, i, j)
    integer, intent(in) :: m, n, lda, start_idx
    real, intent(in) :: A(lda, *)
    integer, intent(out) :: i, j

    real :: maxmag, current_mag
    integer :: k, row_local, row_global

    ! Initialize with top-left of submatrix
    i = start_idx
    j = start_idx
    maxmag = abs(A(start_idx, start_idx))

    do k = start_idx, n
        ! Find local pivot row in this column
        row_local  = isamax(m - start_idx + 1, A(start_idx, k), 1)
        row_global = start_idx + row_local - 1

        current_mag = abs(A(row_global, k))
        if (current_mag > maxmag) then
            maxmag = current_mag
            i = row_global
            j = k
        end if
    end do
end subroutine isamax_2d

subroutine sgetf2_cp(m, n, A, lda, ipiv, jpiv, info)
  implicit none

  !----------------------------------------------------------------------
  !> \brief Computes the LU factorization of a general m-by-n matrix A
  !!        using partial pivoting with row interchanges (unblocked algorithm).
  !!
  !! Factorization:
  !!   A = P * L * U
  !! where P is a permutation matrix, L is unit lower triangular (or
  !! lower trapezoidal if m > n), and U is upper triangular (or
  !! upper trapezoidal if m < n).
  !
  ! Arguments:
  !   m     (in)  : number of rows of A (m >= 0)
  !   n     (in)  : number of columns of A (n >= 0)
  !   A     (in/out) : real(lda,*) array, on entry the matrix A,
  !                    on exit the factors L and U (unit diagonal of L
  !                    is not stored explicitly)
  !   lda   (in)  : leading dimension of A, lda >= max(1,m)
  !   ipiv  (out) : integer(min(m,n)), row pivot indices: row j was swapped
  !                 with row ipiv(j)
  !   jpiv  (out) : integer(m), row pivot indices: row j was swapped
  !                 with row ipiv(j)
  !   info  (out) : = 0: success
  !                 < 0: if info = -k, the k-th argument had an illegal value
  !                 > 0: if info = k, U(k,k) is exactly zero (singular factor)
  !----------------------------------------------------------------------

  ! Arguments
  integer, intent(in)            :: m, n, lda
  integer, intent(out)           :: ipiv(min(m,n)), jpiv(min(m, n)), info
  real,    intent(inout)         :: A(lda, *)

  ! Parameters
  real, parameter :: one = 1.0, zero = 0.0

  ! Local scalars
  real    :: sfmin
  integer :: i, j, jp, ip

  ! External BLAS/LAPACK routines
  real    :: slamch
  integer :: isamax
  external :: slamch, isamax
  external :: sger, sscal, sswap, xerbla

  ! Executable statements

  info = 0
  if (m < 0) then
    info = -1
  else if (n < 0) then
    info = -2
  else if (lda < max(1,m)) then
    info = -4
  end if
  if (info /= 0) then
    call xerbla('SGETF2', -info)
    return
  end if

  ! Quick return if possible
  if (m == 0 .or. n == 0) return

  ! Compute machine safe minimum
  sfmin = slamch('S')

  do j = 1, min(m,n)

    ! To find the pivot, we need to get the largest element in the sub matrix
    ! Loop over (n-j+1)**2 entries to find the largest entry at row x and column y
    ! Permute row j with row x and column j with column y
    ! Apply each permutation in ipiv, which I guess should now be a 2d array?
    ! Currently, row i of the matrix is interchanged with row ipiv(i), so ipiv is a vector

    ! Find row and column of pivot and test for singularity
    call isamax_2d(m, n, lda, A, j, ip, jp)
    
    ipiv(j) = ip
    jpiv(j) = jp

    ! Check for Singularity
    if (A(ip,jp) /= zero) then

      ! row swaps
      if (ip /= j) call sswap(n, A(j, 1), lda, A(ip, 1), lda)

      ! column swaps
      if (jp /= j) call sswap(m, A(1,j), 1, A(1,jp), 1)

      ! Compute elements j+1:m of j-th column
      if (j < m) then
        if (abs(A(j,j)) >= sfmin) then
          call sscal(m-j, one / A(j,j), A(j+1,j), 1)
        else
          do i = 1, m-j
            A(j+i, j) = A(j+i, j) / A(j,j)
          end do
        end if
      end if

    else if (info == 0) then
      info = j
    end if

    ! Update trailing submatrix
    if (j < min(m,n)) then
      call sger(m-j, n-j, -one, A(j+1,j), 1, A(j,j+1), lda, A(j+1,j+1), lda)
    end if

  end do

end subroutine sgetf2_cp
