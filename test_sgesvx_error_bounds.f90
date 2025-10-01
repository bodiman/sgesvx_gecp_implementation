program test_sgesvx_error_bounds
    implicit NONE
    ! EXTERNAL sgesvx

    interface
        subroutine sgesvx_gecp(fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, jpiv, &
                                equed, R, C, B, ldb, X, ldx, rcond, ferr, berr, &
                                work, iwork, info)
            character(len=1), intent(in)  :: fact, trans
            integer,          intent(in)  :: n, nrhs, lda, ldaf, ldb, ldx
            real,             intent(inout) :: A(lda,*), AF(ldaf,*)
            integer,          intent(inout) :: ipiv(*), jpiv(*)
            character(len=1), intent(inout) :: equed
            real,             intent(inout) :: R(*), C(*)
            real,             intent(inout) :: B(ldb,*), X(ldx,*)
            real,             intent(out) :: rcond
            real,             intent(out) :: ferr(*), berr(*)
            real,             intent(inout) :: work(*)
            integer,          intent(inout) :: iwork(*)
            integer,          intent(out) :: info
        end subroutine sgesvx_gecp
    end interface

    ! Optional Optimization Parameters
    character(len=1), parameter :: fact = 'N', trans='N'
    character(len=1) :: equed

    ! Dimensions
    integer, parameter :: n = 3, nrhs = 1 
    integer, parameter :: lda = n, ldaf = n, ldb = n, ldx = n

    real :: AF(lda, n), R(n), C(n)

    !Outputs
    integer :: ipiv(n), jpiv(n), info
    real rcond, ferr(nrhs), berr(nrhs)

    ! Work
    real :: work(4 * n)
    integer :: iwork(n)

    ! System
    real :: A(lda, n), b(ldb, nrhs), x(ldx, nrhs), x_true(ldx, nrhs), l2_error
    real :: result(ldb, nrhs), actual_result(ldb, nrhs)

    ! indices
    integer :: i

    ! Set parameters
    equed = 'N'

    A = RESHAPE((/ &
        4.24320316,       1.46882010,       3.56563759,   & 
        1.41598225,      -1.58827353,      -4.13872623,   & 
        -2.18086958,     -0.302544117,     -0.216189384 &
    /), (/ n, n /), order=(/ 2, 1 /))

    x_true = reshape((/ 0.542767406,     -0.981549621,     -0.464011312 /), (/ n, 1 /))

    b = reshape((/ -0.793143570,       4.24793386,     -0.786428571  /), (/ n, 1 /))

    !! Call with A test matrix, has n rows and columns
    ! CALL sgesvx(fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, &
    !                   equed, R, C, b, ldb, x, ldx, rcond, ferr, berr, &
    !                   work, iwork, info)

    CALL sgesvx_gecp(fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, jpiv, &
                           equed, R, C, b, ldb, x, ldx, rcond, ferr, berr, &
                           work, iwork, info)

    print *, "x calculated"
    print *, x(:, 1)

    print *, ""

    print *, "x true"
    print *, x_true(:, 1)

    print *, ""
    print *, "Square Error"
    l2_error = norm2(x_true - x)
    print *, l2_error

    print *, ""
    print *, "Forward Error"
    print *, ferr

    print *, ""
    print *, "Backward Error"
    print *, berr

end program test_sgesvx_error_bounds

