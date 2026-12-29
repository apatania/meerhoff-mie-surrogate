subroutine run_mie_lognormal(lambda, nr, ni, reff, veff, &
                             nsubr, ngaur, delta, cutoff, max_l, &
                             miec, gsf_out, ncoef)
    implicit double precision (a-h, o-z)
    integer, intent(in) :: nsubr, ngaur, max_l
    double precision, intent(in) :: lambda, nr, ni, reff, veff, delta, cutoff
    double precision, intent(out) :: miec(13), gsf_out(6, 0:max_l)
    integer, intent(out) :: ncoef

    double precision :: u(20000), w(20000), F(4, 20000), coefs(4, 4, 0:20000)
    double precision :: par1, par2, par3, rmin, rmax
    double complex :: m
    integer :: idis, nangle, l, limit

    if (veff .le. 1.d-6) then
        idis = 0
        par1 = reff
        par2 = 0.d0
        par3 = 0.d0
    else
        idis = 5
        par1 = reff
        par2 = veff
        par3 = 0.d0
    end if

    m = dcmplx(nr, -ni)

    call rminmax(idis, nsubr, ngaur, par1, par2, par3, cutoff, rmin, rmax)
    call scatmat(u, w, m, lambda, idis, 0.d0, 180.d0, 1.d0, 1, &
                 nsubr, ngaur, rmin, rmax, par1, par2, par3, delta, F, miec, nangle)

    ncoef = nangle
    call devel(ncoef, nangle, u, w, F, coefs)

    gsf_out = 0.d0
    limit = min(ncoef, max_l)
    do l = 0, limit
        gsf_out(1, l) = coefs(1, 1, l) ! alpha1
        gsf_out(2, l) = coefs(2, 2, l) ! alpha2
        gsf_out(3, l) = coefs(3, 3, l) ! alpha3
        gsf_out(4, l) = coefs(4, 4, l) ! alpha4
        gsf_out(5, l) = coefs(1, 2, l) ! beta1
        gsf_out(6, l) = coefs(3, 4, l) ! beta2
    end do
end subroutine run_mie_lognormal
