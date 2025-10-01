program test_sgetf2_cp
    implicit none

    ! Parameters
    integer, parameter :: num_tests = 5
    real, parameter :: tolerance = 1.0e-6

    ! Variables
    integer :: m, n, lda, info, test_num
    real, allocatable :: A(:,:), A_orig(:,:), L(:,:), U(:,:)
    real, allocatable :: P(:,:), Q(:,:), A_recon(:,:), residual(:,:)
    integer, allocatable :: ipiv(:), jpiv(:)
    real :: max_residual
    logical :: test_passed

    ! External LAPACK/BLAS
    external :: sgetf2_cp, sgemm, sswap, slamch
    real :: slamch

    write(*,*) '========================================'
    write(*,*) ' Testing SGETF2_CP (Complete Pivoting) '
    write(*,*) '========================================'
    write(*,*)

    do test_num = 1, num_tests
        select case(test_num)
            case(1)
                m=3; n=3
                write(*,*) 'Test 1: 3x3 matrix'
            case(2)
                m=4; n=3
                write(*,*) 'Test 2: 4x3 matrix (tall)'
            case(3)
                m=3; n=4
                write(*,*) 'Test 3: 3x4 matrix (wide)'
            case(4)
                m=5; n=5
                write(*,*) 'Test 4: 5x5 Hilbert-like'
            case(5)
                m=6; n=4
                write(*,*) 'Test 5: 6x4 matrix (tall)'
        end select

        lda = max(1,m)

        ! Allocate
        allocate(A(lda,n), A_orig(lda,n))
        allocate(ipiv(min(m,n)), jpiv(min(m,n)))
        allocate(L(m,min(m,n)), U(min(m,n),n))
        allocate(P(m,m), Q(n,n))
        allocate(A_recon(m,n), residual(m,n))

        ! Fill test matrix
        call initialize_matrix(m,n,A,test_num)
        A_orig = A

        write(*,*) 'Original matrix:'
        call print_matrix(m,n,A,lda)

        ! Factorization
        call sgetf2_cp(m,n,A,lda,ipiv,jpiv,info)

        write(*,*) 'INFO =', info
        write(*,*) 'Row pivots:', ipiv
        write(*,*) 'Col pivots:', jpiv

        if (info == 0) then
            ! Extract LU
            call extract_lu(m,n,A,lda,L,U)

            ! Build P,Q
            call build_permutation(m,n,ipiv,jpiv,P,Q)

            ! Reconstruct: A = P^T * (L*U) * Q^T
            call reconstruct(m,n,P,L,U,Q,A_recon)

            ! Residual
            residual = A_orig - A_recon
            max_residual = maxval(abs(residual))

            write(*,*) 'Max residual =', max_residual
            if (max_residual < tolerance) then
                write(*,*) '✓ Test PASSED'
            else
                write(*,*) '✗ Test FAILED'
            end if
        else
            write(*,*) 'Matrix singular or illegal args, INFO=',info
        end if

        write(*,*) '----------------------------------------'
        deallocate(A,A_orig,ipiv,jpiv,L,U,P,Q,A_recon,residual)
    end do

    write(*,*) '========================================'
    write(*,*) ' All tests complete '
    write(*,*) '========================================'

contains

    subroutine initialize_matrix(m,n,A,test_num)
        integer,intent(in)::m,n,test_num
        real,intent(out)::A(m,n)
        integer::i,j

        select case(test_num)
        case(1)
            A = reshape([1.0,2.0,3.0, &
                         4.0,5.0,6.0, &
                         7.0,8.0,10.0],[m,n])
        case(2)
            A = reshape([1.0,2.0,3.0,4.0, &
                         5.0,6.0,7.0,8.0, &
                         9.0,10.0,11.0,12.0],[m,n])
        case(3)
            A = reshape([1.0,2.0,3.0, &
                         4.0,5.0,6.0, &
                         7.0,8.0,9.0, &
                         10.0,11.0,12.0],[m,n])
        case(4)
            do i=1,m
                do j=1,n
                    A(i,j) = 1.0/real(i+j-1)
                end do
            end do
        case(5)
            A = reshape([ (real(i), i=1,m*n) ], [m,n])
        end select
    end subroutine

    subroutine print_matrix(m,n,A,lda)
        integer,intent(in)::m,n,lda
        real,intent(in)::A(lda,*)
        integer::i,j
        do i=1,m
            write(*,'(100F8.3)') (A(i,j), j=1,n)
        end do
    end subroutine

    subroutine extract_lu(m,n,A,lda,L,U)
        integer,intent(in)::m,n,lda
        real,intent(in)::A(lda,*)
        real,intent(out)::L(m,min(m,n)),U(min(m,n),n)
        integer::i,j
        L=0.0; U=0.0
        do i=1,m
            do j=1,min(i,min(m,n))
                if (i==j) then
                    L(i,j)=1.0
                else if (i>j) then
                    L(i,j)=A(i,j)
                end if
            end do
        end do
        do i=1,min(m,n)
            do j=i,n
                U(i,j)=A(i,j)
            end do
        end do
    end subroutine

    subroutine build_permutation(m,n,ipiv,jpiv,P,Q)
        integer,intent(in)::m,n,ipiv(*),jpiv(*)
        real,intent(out)::P(m,m),Q(n,n)
        integer::i,j,k

        P=0.0; Q=0.0
        do i=1,m; P(i,i)=1.0; end do
        do i=1,n; Q(i,i)=1.0; end do

        ! Row perms
        do k=1,min(m,n)
            if (ipiv(k)/=k) then
                call sswap(m,P(k,1),m,P(ipiv(k),1),m)
            end if
        end do

        ! Col perms
        do k=1,min(m,n)
            if (jpiv(k)/=k) then
                call sswap(n,Q(1,k),1,Q(1,jpiv(k)),1)
            end if
        end do
    end subroutine

    subroutine reconstruct(m,n,P,L,U,Q,A_recon)
        integer,intent(in)::m,n
        real,intent(in)::P(m,m),L(m,min(m,n)),U(min(m,n),n),Q(n,n)
        real,intent(out)::A_recon(m,n)
        real::temp1(m,n),temp2(m,n)

        ! temp1 = L*U
        call sgemm('N','N',m,n,min(m,n),1.0,L,m,U,min(m,n),0.0,temp1,m)

        ! temp2 = P^T * temp1
        call sgemm('T','N',m,n,m,1.0,P,m,temp1,m,0.0,temp2,m)

        ! A_recon = temp2 * Q^T
        call sgemm('N','T',m,n,n,1.0,temp2,m,Q,n,0.0,A_recon,m)
    end subroutine

end program test_sgetf2_cp
