program generate_random_system

    ! Dimension of Square Matrix
    integer :: n

    ! A and x to be allocated in the heap
    real, allocatable :: A(:, :), x(:), b(:)

    ! Loop indices and random values
    integer :: i, j
    real :: r

    call random_seed()

    ! Randomly generate dimension between 3 and 3
    call random_number(r)
    n = 3 + int(r * 0)

    ! Set dimensions of A
    allocate(A(n, n))
    allocate(x(n))
    allocate(b(n))

    ! Random Entries Between -5 and 5
    do i = 1, n
        do j = 1, N
            call random_number(r)
            A(i, j) = r * 10 - 5
        end do
    end do

    do i = 1, n
        call random_number(r)
        x(i) = r * 2 - 1
    end do

    b = matmul(A, x)

    print *, "Printing A"

    do i = 1, n
        print *, A(i, :)
    end do

    print *, "Printing x"
    print *, x(:)

    print *, "Printing b"

    print *, b(:)

end program generate_random_system

    