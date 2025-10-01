program test_sgesvx_gecp
    implicit none
    
    ! Test parameters
    integer, parameter :: num_tests = 2
    real, parameter :: tolerance = 1.0e-5
    
    ! Variables
    integer :: n, nrhs, lda, ldaf, ldb, ldx, info, i, j, test_num
    real, allocatable :: A(:,:), AF(:,:), B(:,:), X(:,:), X_exact(:,:)
    real, allocatable :: R(:), C(:), ferr(:), berr(:), work(:)
    integer, allocatable :: ipiv(:), jpiv(:), iwork(:)
    character(len=1) :: fact, trans, equed
    real :: rcond, max_error
    logical :: test_passed
    
    ! External procedures
    external :: sgesvx_gecp, slamch, sgemm
    real :: slamch
    
    write(*,*) '========================================'
    write(*,*) 'Testing SGESVX_GECP (Complete Pivoting)'
    write(*,*) '========================================'
    write(*,*)
    
    ! Test different matrix sizes
    do test_num = 1, num_tests
        select case(test_num)
            case(1)
                n = 3; nrhs = 1
                write(*,*) 'Test 1: 3x3 matrix, 1 RHS'
            case(2)
                n = 4; nrhs = 1
                write(*,*) 'Test 2: 4x4 matrix, 1 RHS'
        end select
        
        lda = max(1, n)
        ldaf = max(1, n)
        ldb = max(1, n)
        ldx = max(1, n)
        
        ! Allocate arrays
        allocate(A(lda, n), AF(ldaf, n))
        allocate(B(ldb, nrhs), X(ldx, nrhs), X_exact(n, nrhs))
        allocate(R(n), C(n), ferr(nrhs), berr(nrhs))
        allocate(work(4*n), iwork(n))
        allocate(ipiv(n), jpiv(n))
        
        ! Initialize test matrix and exact solution
        call initialize_test_system(n, nrhs, A, lda, X_exact, n, test_num)
        
        ! Compute right-hand side: B = A * X_exact
        call sgemm('N', 'N', n, nrhs, n, 1.0, A, lda, X_exact, n, 0.0, B, ldb)
        
        write(*,*) 'Matrix A:'
        call print_matrix(n, n, A, lda)
        write(*,*) 'Right-hand side B:'
        call print_matrix(n, nrhs, B, ldb)
        write(*,*) 'Exact solution X:'
        call print_matrix(n, nrhs, X_exact, n)
        
        ! Set parameters for sgesvx_gecp
        fact = 'N'    ! Factor the matrix
        trans = 'N'   ! Solve A*X = B
        equed = 'N'   ! No equilibration
        
        ! Call sgesvx_gecp
        call sgesvx_gecp(fact, trans, n, nrhs, A, lda, AF, ldaf, ipiv, jpiv, &
                        equed, R, C, B, ldb, X, ldx, rcond, ferr, berr, &
                        work, iwork, info)
        
        write(*,*) 'INFO =', info
        write(*,*) 'RCOND =', rcond
        write(*,*) 'Row pivots (ipiv):', ipiv
        write(*,*) 'Col pivots (jpiv):', jpiv
        write(*,*) 'Forward error bounds (ferr):', ferr
        write(*,*) 'Backward error bounds (berr):', berr
        
        if (info == 0) then
            write(*,*) 'Solution successful!'
            write(*,*) 'Computed solution X:'
            call print_matrix(n, nrhs, X, ldx)
            
            ! Compute error
            max_error = 0.0
            do j = 1, nrhs
                do i = 1, n
                    max_error = max(max_error, abs(X(i, j) - X_exact(i, j)))
                end do
            end do
            
            write(*,*) 'Maximum error:', max_error
            
            ! Check if test passed
            test_passed = (max_error < tolerance)
            
            if (test_passed) then
                write(*,*) '✓ Test PASSED'
            else
                write(*,*) '✗ Test FAILED'
            end if
            
        else if (info == n + 1) then
            write(*,*) 'Matrix is near-singular (RCOND < machine epsilon)'
        else if (info > 0) then
            write(*,*) 'Matrix is singular at step', info
        else
            write(*,*) 'Error in input parameters, INFO =', info
        end if
        
        write(*,*) '----------------------------------------'
        write(*,*)
        
        ! Deallocate arrays
        deallocate(A, AF, B, X, X_exact, R, C, ferr, berr, work, iwork, ipiv, jpiv)
    end do
    
    write(*,*) '========================================'
    write(*,*) 'Testing complete!'
    write(*,*) '========================================'

contains

    subroutine initialize_test_system(n, nrhs, A, lda, X_exact, ldx, test_num)
        integer, intent(in) :: n, nrhs, lda, ldx, test_num
        real, intent(out) :: A(lda, n), X_exact(ldx, nrhs)
        integer :: i, j
        
        select case(test_num)
            case(1)  ! 3x3 well-conditioned matrix
                A = reshape([1.0, 2.0, 3.0, &
                           4.0, 5.0, 6.0, &
                           7.0, 8.0, 10.0], [lda, n])
                X_exact = reshape([1.0, 2.0, 3.0], [ldx, nrhs])
            case(2)  ! 4x4 matrix
                A = reshape([1.0, 2.0, 3.0, 4.0, &
                           5.0, 6.0, 7.0, 8.0, &
                           9.0, 10.0, 11.0, 12.0, &
                           13.0, 14.0, 15.0, 16.0], [lda, n])
                X_exact = reshape([1.0, 2.0, 3.0, 4.0], [ldx, nrhs])
        end select
    end subroutine initialize_test_system

    subroutine print_matrix(m, n, A, lda)
        integer, intent(in) :: m, n, lda
        real, intent(in) :: A(lda, *)
        integer :: i, j
        
        do i = 1, m
            write(*,'(100F8.3)') (A(i, j), j = 1, n)
        end do
        write(*,*)
    end subroutine print_matrix

end program test_sgesvx_gecp
