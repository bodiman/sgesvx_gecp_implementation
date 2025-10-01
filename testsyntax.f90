program testsyntax
    interface test
        subroutine foo(n)
            integer, intent(in) :: n
        end subroutine
    end interface test
    
    print *, "Hello World"
end program testsyntax
