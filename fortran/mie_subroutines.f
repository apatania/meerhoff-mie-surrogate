      subroutine rminmax( idis, nsubr, ngaur, par1, par2, par3, cutoff          
     +                  , rmin, rmax )                                          
************************************************************************        
*  Find the integration bounds rmin and rmax for the integration over  *        
*  a size distribution. These bounds are chosen such that the size     *        
*  distribution falls below the user specified cutoff. It is essential *        
*  that the size distribution is normalized such that the integral     *        
*  over all r is equal to one !                                        *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      parameter( eps = 1.d-10 )                                                 
      double precision nwithr                                                   
      dimension r(1), nwithr(1)                                                 
*                                                                               
      if (idis.eq.0) then                                                       
         rmin= par1                                                             
         rmax= par1                                                             
      else                                                                      
          goto (10,20,30,40,50,60,70,80) idis                                   
          write(*,*) ' rminmax: illegal size distribution index :',idis         
          stop 'in rminmax illegal size distribution index'                     
************************************************************************        
   10     sef = 1.D0/dsqrt(par2+3.D0)                                           
          ref = 1.D0/(sef*sef*par2)                                             
          rref= ref                                                             
          goto 100                                                              
                                                                                
   20     ref = par1                                                            
          sef = dsqrt(par2)                                                     
          rref= ref                                                             
          goto 100                                                              
                                                                                
   30     sef = dsqrt(par3)                                                     
          ref = dmax1(par1,par2)+sef                                            
          rref= dmin1(par1,par2)                                                
          goto 100                                                              
                                                                                
   40     sef = dsqrt(dexp(dlog(par2)**2)-1.d0)                                 
          ref = par1*(1.D0+sef*sef)**0.4D0                                      
          rref= ref                                                             
          goto 100                                                              
                                                                                
   50     ref = par1                                                            
          sef = dsqrt(ref)                                                      
          rref= ref                                                             
          goto 100                                                              
                                                                                
   60     rmin= par2                                                            
          rmax= par3                                                            
          goto 999                                                              
                                                                                
   70     ref = par2                                                            
          sef = 2.D0*sef                                                        
          rref=0.5D0*ref                                                        
          goto 100                                                              
                                                                                
   80     ref = (par1/(par2*par3))**par3                                        
          sef = 2.D0*ref                                                        
          rref= 0.5D0*ref                                                       
************************************************************************        
*  search for a value of r such that the size distribution                      
*  is less than the cutoff. Start the search at ref+sef which          *        
*  guarantees that such a value will be found on the TAIL of the       *        
*  distribution.                                                       *        
************************************************************************        
  100     r(1) = ref+sef                                                        
          r0   = ref                                                            
  200          call sizedis( idis, par1, par2, par3, r, 1, nwithr )             
          if (nwithr(1) .gt. cutoff) then                                       
              r0   = r(1)                                                       
              r(1) = 2.D0*r(1)                                                  
              goto 200                                                          
          endif                                                                 
          r1 = r(1)                                                             
************************************************************************        
*  Now the size distribution assumes the cutoff value somewhere        *        
*  between r0 and r1  Use bisection to find the corresponding r        *        
************************************************************************        
  300     r(1) = 0.5D0*(r0+r1)                                                  
          call sizedis( idis, par1, par2, par3, r, 1, nwithr )                  
          if (nwithr(1) .gt. cutoff) then                                       
              r0 = r(1)                                                         
          else                                                                  
              r1 = r(1)                                                         
          endif                                                                 
          if ((r1-r0) .gt. eps) goto 300                                        
          rmax = 0.5D0*(r0+r1)                                                  
************************************************************************        
*  Search for a value of r on the low end of the size distribution     *        
*  such that the distribution falls below the cutoff. There is no      *        
*  guarantee that such a value exists, so use an extra test to see if  *        
*  the search comes very near to r = 0                                 *        
************************************************************************        
          r1 = rref                                                             
          r0 = 0.D0                                                             
  400     r(1) = 0.5D0*r1                                                       
          call sizedis( idis, par1, par2, par3, r, 1, nwithr )                  
          if (nwithr(1) .gt. cutoff) then                                       
              r1 = r(1)                                                         
              if (r1 .gt. eps) goto 400                                         
          else                                                                  
              r0 = r(1)                                                         
          endif                                                                 
************************************************************************        
*  Possibly the size distribution goes through cutoff between r0       *        
*  and r1 try to find the exact value of r where this happens by       *        
*  bisection.                                                          *        
*  In case there is no solution, the algorithm will terminate soon.    *        
************************************************************************        
  500     r(1) = 0.5D0*(r0+r1)                                                  
          call sizedis( idis, par1, par2, par3, r, 1, nwithr )                  
          if (nwithr(1) .gt. cutoff) then                                       
              r1 = r(1)                                                         
          else                                                                  
              r0 = r(1)                                                         
          endif                                                                 
          if ((r1-r0) .gt. eps) goto 500                                        
          if(r1 .le. eps) then                                                  
              rmin = 0.D0                                                       
          else                                                                  
              rmin = 0.5D0*(r0+r1)                                              
          endif                                                                 
      endif                                                                     
  999 continue                                                                  
      return                                                                    
      end                                                                       
                                                                                
                                                                                
      subroutine sizedis( idis, par1, par2, par3, r, numr, nwithr )             
************************************************************************        
*  Calculate the size distribution n(r) for the numr radius values     *        
*  contained in array r and return the results through the array nwithr*        
*  The size distributions are normalized such that the integral over   *        
*  all r is equal to one.                                              *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      double precision nwithr, logC, logC1, logC2                               
      dimension r(numr),nwithr(numr)                                            
*                                                                               
      pi     = dacos(-1.d0)                                                     
      root2p = dsqrt(pi+pi)                                                     
      if (idis .eq. 0) return                                                   
      goto (10, 20, 30, 40, 50, 60, 70, 80 ) idis                               
      write(*,*) ' sizedis: illegal index : ',idis                              
      stop 'illegal index in sizedis'                                           
************************************************************************        
*  1 TWO PARAMETER GAMMA with alpha and b given                        *        
************************************************************************        
   10 alpha = par1                                                              
      b     = par2                                                              
      alpha1= alpha+1.D0                                                        
      logC  = alpha1*dlog(b)-gammln(alpha1)                                     
      do 11 i=1, numr                                                           
          nwithr(i) = dexp(logC+alpha*dlog(r(i))-b*r(i))                        
   11 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  2 TWO PARAMETER GAMMA with par1= reff and par2= veff given          *        
************************************************************************        
   20 alpha = 1.D0/par2 - 3.D0                                                  
      b     = 1.D0/(par1*par2)                                                  
      alpha1= alpha+1.D0                                                        
      logC  = alpha1*dlog(b)-gammln(alpha1)                                     
      do 21 i=1, numr                                                           
          nwithr(i) = dexp(logC+alpha*dlog(r(i))-b*r(i))                        
   21 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  3 BIMODAL GAMMA with equal mode weights                             *        
************************************************************************        
   30 alpha = 1.D0/par3 - 3.D0                                                  
      b1    = 1.D0/(par1*par3)                                                  
      b2    = 1.D0/(par2*par3)                                                  
      gamlna= gammln(alpha+1.D0)                                                
      logC1 = (alpha+1.D0)*dlog(b1)-gamlna                                      
      logC2 = (alpha+1.D0)*dlog(b2)-gamlna                                      
      do 31 i=1, numr                                                           
          nwithr(i) = 0.5D0*( dexp(logC1+alpha*dlog(r(i))-b1*r(i))              
     +                      + dexp(logC2+alpha*dlog(r(i))-b2*r(i)) )            
   31 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  4 LOG NORMAL with rg and sigma given                                *        
************************************************************************        
   40 flogrg = dlog(par1)                                                       
      flogsi = dabs(dlog(par2))                                                 
      C      = 1.D0/(root2p*flogsi)                                             
      fac    = -0.5D0/(flogsi*flogsi)                                           
      do 41 i=1, numr                                                           
          nwithr(i) = C * dexp( fac*(dlog(r(i))-flogrg)**2 ) / r(i)             
   41 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  5 LOG NORMAL with reff and veff given                               *        
************************************************************************        
   50 rg     = par1/(1.D0+par2)**2.5D0                                          
      flogrg = dlog(rg)                                                         
      flogsi = dsqrt(dlog(1.D0+par2))                                           
      C      = 1.D0/(root2p*flogsi)                                             
      fac    = -0.5D0/(flogsi*flogsi)                                           
      do 51 i=1, numr                                                           
          nwithr(i) = C * dexp( fac*(dlog(r(i))-flogrg)**2 ) / r(i)             
   51 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  6 POWER LAW                                                         *        
************************************************************************        
   60 alpha = par1                                                              
      rmin  = par2                                                              
      rmax  = par3                                                              
      if (dabs(alpha+1.D0) .lt. 1.d-10) then                                    
          C = 1.D0/dlog(rmax/rmin)                                              
      else                                                                      
          alpha1 = alpha-1.d0                                                   
          C = alpha1 * rmax**alpha1 / ((rmax/rmin)**alpha1-1.d0)                
      endif                                                                     
      do 61 i=1, numr                                                           
          if ((r(i) .lt. rmax) .and. (r(i) .gt. rmin)) then                     
              nwithr(i) = C*r(i)**(-alpha)                                      
          else                                                                  
              nwithr(i) = 0.D0                                                  
          endif                                                                 
   61 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  7 MODIFIED GAMMA with alpha, rc and gamma given                     *        
************************************************************************        
   70 alpha = par1                                                              
      rc    = par2                                                              
      gamma = par3                                                              
      b     = alpha / (gamma*rc**gamma)                                         
      aperg = (alpha+1.D0)/gamma                                                
      logC  = dlog(gamma) + aperg*dlog(b) - gammln(aperg)                       
      do 71 i=1, numr                                                           
          nwithr(i) = dexp( logC + alpha*dlog(r(i)) - b*r(i)**gamma )           
   71 continue                                                                  
      goto 999                                                                  
************************************************************************        
*  8 MODIFIED GAMMA with alpha, b and gamma given                      *        
************************************************************************        
   80 alpha = par1                                                              
      b     = par2                                                              
      gamma = par3                                                              
      aperg = (alpha+1.D0)/gamma                                                
      logC  = dlog(gamma) + aperg*dlog(b) - gammln(aperg)                       
      do 81 i=1, numr                                                           
          nwithr(i) = dexp( logC + alpha*dlog(r(i)) - b*r(i)**gamma )           
   81 continue                                                                  
************************************************************************        
  999 if (numr .le. 1) return                                                   
      return                                                                    
      end                                                                       
                                                                                
                                                                                
      function gammln(xarg)                                                     
************************************************************************        
*  Return the value of the natural logarithm of the gamma function.    *        
*  The argument xarg must be real and positive.                        *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      parameter( eps = 1.d-7, one = 1.D0, two = 2.D0, half = 0.5D0              
     +         , fpf = 5.5D0 )                                                  
      dimension cof(6)                                                          
      data cof,stp/76.18009173D0,-86.50532033D0, 24.01409822D0                  
     +   ,-1.231739516D0, 0.120858003D-2, -0.536382D-5, 2.50662827465D0/        
      pi = 4.D0*datan(1.D0)                                                     
      if (xarg .le. 0.D0) then                                                  
        write(*,*) ' gammln: called with negative argument xarg = ',xarg        
        stop 'function gammln called with negative value'                       
      endif                                                                     
      if (dabs(xarg-one) .lt. eps) then                                         
          write(*,*) ' gammln: argument too close to one for algorithm'         
          stop ' in function gammln argument too close to one'                  
      endif                                                                     
      if (xarg .ge. one) then                                                   
          xx = xarg                                                             
      else                                                                      
          xx = xarg+two                                                         
      endif                                                                     
      x = xx-one                                                                
      tmp = x+fpf                                                               
      tmp = (x+half)*dlog(tmp)-tmp                                              
      ser = one                                                                 
      do 11 j=1, 6                                                              
          x = x+one                                                             
          ser = ser+cof(j)/x                                                    
   11 continue                                                                  
      gtmp = tmp+dlog(stp*ser)                                                  
      if  (xarg .gt. one) then                                                  
          gammln = gtmp                                                         
      else                                                                      
          pix = pi*(one-xarg)                                                   
          gammln = dlog(pix/dsin(pix))-gtmp                                     
      endif                                                                     
      return                                                                    
      end                                                                       
c                                                                               
c                                                                               
      subroutine scatmat( u, wth, m, lambda, ndis                               
     +                  , thmin, thmax, step, develop                           
     +                  , nsub, ngauss, rmin, rmax                              
     +                  , par1, par2, par3                                      
     +                  , delta, F, miec, nangle )                              
************************************************************************        
*  Calculate the scattering matrix of an ensemble of homogenous        *        
*  spheres.                                                            *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      parameter( NDn=30000, NDr=1000, NDang=20000 )                              
      double complex   m, ci, d, Splusf, Sminf, cSplusf                         
      double complex   cSminf, Splusb, Sminb, cSplusb, cSminb                   
      double complex   an(NDn), bn(NDn)                                         
      double precision lambda, nwithr, miec, numpar, thmin, thmax, step         
      integer     develop                                                       
      dimension   u(NDang), wth(NDang), F(4,NDang)                              
      dimension   pi(NDn), tau(NDn), fi(0:NDn), chi(0:NDn)                      
      dimension   D(NDn), miec(13)                                              
      dimension   r(NDr), w(NDr), nwithr(NDr)                                   
      dimension   facf(NDn), facb(NDn)                                          
      logical     symth                                                         
************************************************************************        
*  Initialization                                                      *        
************************************************************************        
      do 10 j=1,NDang                                                           
          do 10 k=1,4                                                           
   10         F(k,j)=0.D0                                                       
      Csca  = 0.D0                                                              
      Cext  = 0.D0                                                              
      numpar= 0.D0                                                              
      G     = 0.D0                                                              
      reff  = 0.D0                                                              
      nfou  = 0                                                                 
      fac90 = 1.D0                                                              
      ci    = dcmplx(0.D0,1.D0)                                                 
      call tstsym( develop, thmin, thmax, step, symth )                         
************************************************************************        
*  Constants                                                           *        
************************************************************************        
      pie   = dacos(-1.d0)                                                      
      radfac= pie/180.D0                                                        
      rtox  = 2.D0*pie/lambda                                                   
      fakt  = lambda*lambda/(2.D0*pie)                                          
      nfac  = 0                                                                 
************************************************************************        
*  distinguish between distribution or not                             *        
************************************************************************        
      if (ndis.eq.0) then                                                       
         w(1)     = 1.D0                                                        
         r(1)     = rmin                                                        
         nwithr(1)= 1.D0                                                        
         nsub     = 1                                                           
         ngauss   = 1                                                           
         dr       = 0.D0                                                        
      else                                                                      
         dr = (rmax-rmin)/dble(nsub)                                            
         call gauleg(  ngauss, ngauss, (rmax-dr) , rmax ,r ,w )                 
         call sizedis( ndis, par1, par2, par3, r, ngauss, nwithr )              
      endif                                                                     
************************************************************************        
*  Start integration over radius r with largest radius !               *        
************************************************************************        
      do 60 l=nsub,1,-1                                                         
      do 50 i=ngauss,1,-1                                                       
*                                                                               
      sw   = nwithr(i)*w(i)                                                     
      x    = rtox*r(i)                                                          
      nmax = x + 4.05D0*x**(1.D0/3.D0) + 20                                     
      nfi  = nmax+60                                                            
      zabs = x*cdabs(m)                                                         
      nD   = zabs + 4.05D0*zabs**(1.D0/3.D0) + 70                               
      if ((nD.gt.NDn) .or. (nfi.gt.NDn)) then                                   
          write(*,*) ' scatmat: estimated number of Mie-terms:',nD              
          write(*,*) '          for particle sizeparameter   :',x               
          write(*,*) '          maximum NDn is only          : ',NDn            
          stop 'in scatmat no room for all Mie terms'                           
      endif                                                                     
      call fichid( m, x, nfi, nmax, nD, fi, chi, D )                            
      call anbn( m, x, nmax, fi, chi, D, an, bn )                               
************************************************************************        
*  Precompute the factor (2n+1)/(n*(n+1)) needed in Mie sum over n     *        
************************************************************************        
      if (nmax .gt. nfac) then                                                  
          do 26 n=nfac+1, nmax                                                  
              facf(n) = dble(2*n+1)/dble(n*(n+1))                               
              facb(n) = facf(n)                                                 
              if (mod(n,2) .eq. 1) facb(n) = -facb(n)                           
   26     continue                                                              
          nfac = nmax                                                           
      endif                                                                     
************************************************************************        
*  Calculate extinction and scattering cross section                   *        
************************************************************************        
      Cextsum = 0.D0                                                            
      Cscasum = 0.D0                                                            
      nstop = nmax                                                              
      do 52 n=1, nmax                                                           
          aux = (2.D0*dble(n)+1.D0) *                                           
     +             dabs(dble(an(n)*conjg(an(n)) + bn(n)*conjg(bn(n))))          
          Cscasum = Cscasum + aux                                               
          Cextsum = Cextsum + (2.D0*n+1.D0)*dble(an(n)+bn(n))                   
          if (aux .lt. delta) then                                              
              nstop = n                                                         
              goto 53                                                           
          endif                                                                 
   52 continue                                                                  
   53 nfou = nstop                                                              
      if (nfou .ge. nmax) then                                                  
          write(*,*) ' WARNING from scatmat : Mie sum not converged for'        
     +           ,' scattering cross section'                                   
          write(*,*) '   radius r = ',r(i),' sizeparameter x = ',x              
     +           ,' sizedistribution nr. ',ndis                                 
          write(*,*) '   Re(m) = ',dble(m),' Im(m) = ',dimag(m)                 
          write(*,*) '   a priori estimate of number of Mie terms:',nmax        
          write(*,*) '   term ',nmax,' for Csca was ',aux                       
          write(*,*) '   should have been less than ',delta                     
          write(*,*) '   the a priori estimate will be used'                    
      endif                                                                     
************************************************************************        
*  Only for the first run through the loop set points in u= dcos(th)   *        
************************************************************************        
      if ((l.eq.nsub) .and. (i.eq.ngauss)) then                                 
          if (develop .eq. 1) then                                              
              nangle = 2*nfou+2                                                 
              if (nangle .gt. NDang) then                                       
                 write(*,*) ' scatmat: need too many integration angles'        
     +                  ,' nangle=',nangle                                      
                 write(*,*) '       maximum array size NDang = ',NDang          
                 stop 'too many integration angles'                             
              endif                                                             
              call gauleg(nangle,nangle,-1.d0,1.D0,u,wth)                       
          else                                                                  
              nangle = idnint((thmax-thmin)/step) + 1                           
              if (nangle .gt. NDang) then                                       
                 write(*,*) ' scatmat : need too many scattering angles'        
     +                  ,' nangle=',nangle                                      
                 write(*,*) '       maximum array size NDang = ',NDang          
                 stop 'too many scattering angles'                              
              endif                                                             
              wfac = 2.d0/dble(nangle)                                          
              do 260 iang=1, nangle                                             
                  th = thmin + dble(iang-1)*step                                
                  u(nangle+1-iang) = dcos( radfac*th )                          
                  wth(iang) = wfac                                              
  260         continue                                                          
          endif                                                                 
      endif                                                                     
************************************************************************        
*  Integration for normalization of size distibution, geometrical      *        
*  cross section and effective radius                                  *        
************************************************************************        
      numpar = numpar+sw                                                        
      G      = G     +sw*r(i)*r(i)                                              
      reff   = reff  +sw*r(i)*r(i)*r(i)                                         
      if (symth) then                                                           
        if (mod(nangle,2) .eq. 1) then                                          
            nhalf = (nangle+1)/2                                                
            fac90 = 0.5D0                                                       
        else                                                                    
            nhalf = nangle/2                                                    
        endif                                                                   
*                                                                               
        do 40 j=1, nhalf                                                        
            call pitau( u(j), nmax, pi, tau )                                   
            Splusf = dcmplx(0.D0,0.D0)                                          
            Sminf  = dcmplx(0.D0,0.D0)                                          
            Splusb = dcmplx(0.D0,0.D0)                                          
            Sminb  = dcmplx(0.D0,0.D0)                                          
            do 20 n=1,nfou                                                      
                Splusf = Splusf + facf(n)*(an(n)+bn(n)) * (pi(n)+tau(n))        
                Sminf  = Sminf  + facf(n)*(an(n)-bn(n)) * (pi(n)-tau(n))        
                Splusb = Splusb + facb(n)*(an(n)+bn(n)) * (pi(n)-tau(n))        
                Sminb  = Sminb  + facb(n)*(an(n)-bn(n)) * (pi(n)+tau(n))        
   20       continue                                                            
            cSplusf = conjg(Splusf)                                             
            cSminf  = conjg(Sminf )                                             
            cSplusb = conjg(Splusb)                                             
            cSminb  = conjg(Sminb )                                             
            k = nangle-j+1                                                      
            F(1,j) = F(1,j) +    sw*(Splusf*cSplusf + Sminf *cSminf)            
            F(2,j) = F(2,j) -    sw*(Sminf *cSplusf + Splusf*cSminf)            
            F(3,j) = F(3,j) +    sw*(Splusf*cSplusf - Sminf *cSminf)            
            F(4,j) = F(4,j) + ci*sw*(Sminf *cSplusf - Splusf*cSminf)            
            F(1,k) = F(1,k) +    sw*(Splusb*cSplusb + Sminb *cSminb)            
            F(2,k) = F(2,k) -    sw*(Sminb *cSplusb + Splusb*cSminb)            
            F(3,k) = F(3,k) +    sw*(Splusb*cSplusb - Sminb *cSminb)            
            F(4,k) = F(4,k) + ci*sw*(Sminb *cSplusb - Splusb*cSminb)            
   40   continue                                                                
      else                                                                      
        do 400 j=1, nangle                                                      
            call pitau( u(j), nmax, pi, tau )                                   
            Splusf = dcmplx(0.D0,0.D0)                                          
            Sminf  = dcmplx(0.D0,0.D0)                                          
            do 200 n=1,nfou                                                     
                Splusf = Splusf + facf(n)*(an(n)+bn(n)) * (pi(n)+tau(n))        
                Sminf  = Sminf  + facf(n)*(an(n)-bn(n)) * (pi(n)-tau(n))        
  200       continue                                                            
            cSplusf = conjg(Splusf)                                             
            cSminf  = conjg(Sminf )                                             
            k = nangle-j+1                                                      
            F(1,j) = F(1,j) +      sw*(Splusf*cSplusf + Sminf *cSminf)          
            F(2,j) = F(2,j) -      sw*(Sminf *cSplusf + Splusf*cSminf)          
            F(3,j) = F(3,j) +      sw*(Splusf*cSplusf - Sminf *cSminf)          
            F(4,j) = F(4,j) + ci*sw*(Sminf *cSplusf - Splusf*cSminf)            
  400   continue                                                                
      endif                                                                     
************************************************************************        
*  Integration for cross sections, shift radius to next subinterval    *        
************************************************************************        
      Csca = Csca + sw*Cscasum                                                  
      Cext = Cext + sw*Cextsum                                                  
      r(i) = r(i) - dr                                                          
   50 continue                                                                  
      if (l .ne. 1)                                                             
     +         call sizedis( ndis, par1, par2, par3, r, ngauss, nwithr )        
   60 continue                                                                  
************************************************************************        
*  End of integration over size distribution                           *        
************************************************************************        
      do 70 j=1,nangle                                                          
          do 70 k=1,4                                                           
   70         F(k,j)= F(k,j)/(2.D0*Csca)                                        
      if (symth) then                                                           
          do 80 k=1,4                                                           
   80         F(k,nhalf) = fac90*F(k,nhalf)                                     
      endif                                                                     
      G     = pie*G                                                             
      Csca  = Csca*fakt                                                         
      Cext  = Cext*fakt                                                         
      Qsca  = Csca/G                                                            
      Qext  = Cext/G                                                            
      albedo= Csca/Cext                                                         
      volume= (4.d0/3.d0)*pie*reff                                              
      reff  = pie*reff/G                                                        
      xeff  = rtox*reff                                                         
*                                                                               
      miec(1) = Csca                                                            
      miec(2) = Cext                                                            
      miec(3) = Qsca                                                            
      miec(4) = Qext                                                            
      miec(5) = albedo                                                          
      miec(6) = G                                                               
      miec(7) = reff                                                            
      miec(8) = xeff                                                            
      miec(9) = numpar                                                          
      miec(10)= volume                                                          
*                                                                               
      return                                                                    
      end                                                                       
                                                                                
                                                                                
      subroutine tstsym( develop, thmin, thmax, step, symth )                   
************************************************************************        
*  Test if the set of theta points is symmetrical around 90 degrees    *        
************************************************************************        
      implicit double precision(a-h,o-z)                                        
      parameter( eps=1.d-6, heps=0.5d0*eps )                                    
      integer develop                                                           
      logical symth                                                             
      symth = .false.                                                           
      if (develop .eq. 1) then                                                  
          symth = .true.                                                        
      else                                                                      
          if ( (dabs( 180.d0 - thmin - thmax ) .lt. eps)  .and.                 
     +         (dmod( thmax-thmin+heps, step ) .lt. eps) )                      
     +              symth = .true.                                              
      endif                                                                     
      return                                                                    
      end                                                                       
                                                                                
                                                                                
      subroutine fichid( m, x, nchi, nmax, nD, psi, chi, D )                    
************************************************************************        
*  Calculate functions psi(x)  chi(x) and D(z) where z = mx.           *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      double complex D,m,z, perz, zn1                                           
      dimension psi(0:nchi), chi(0:nmax+1), D(nd)                               
*                                                                               
      z = m*x                                                                   
      perz = 1.D0/z                                                             
      perx = 1.D0/x                                                             
      sinx = dsin(x)                                                            
      cosx = dcos(x)                                                            
      do 10 n=nchi-1, 0, -1                                                     
          psi(n) = 1.D0 / (dble(2*n+1)/x - psi(n+1))                            
   10 continue                                                                  
      D(nD) = dcmplx(0.D0,0.D0)                                                 
      do 20 n=nD - 1, 1, -1                                                     
          zn1 = dble(n+1)*perz                                                  
          D(n) = zn1 - 1.D0/(D(n+1)+zn1)                                        
   20 continue                                                                  
      psi(0) = sinx                                                             
      psi1   = psi(0)*perx - cosx                                               
      if (dabs(psi1) .gt. 1.d-4) then                                           
          psi(1) = psi1                                                         
          do 30 n=2,nmax                                                        
              psi(n) = psi(n)*psi(n-1)                                          
   30     continue                                                              
      else                                                                      
          do 35 n=1,nmax                                                        
              psi(n) = psi(n)*psi(n-1)                                          
   35     continue                                                              
      endif                                                                     
      chi(0) = cosx                                                             
      chi(1) = chi(0)*perx + sinx                                               
      do 40 n=1, nmax-1                                                         
          chi(n+1) = dble(2*n+1)*chi(n)*perx - chi(n-1)                         
   40 continue                                                                  
      return                                                                    
      end                                                                       
                                                                                
                                                                                
      subroutine anbn( m, x, nmax, psi, chi, d, an, bn )                        
************************************************************************        
*  Calculate the Mie coefficients an and bn.                           *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      parameter( NDn=30000 )                                                    
      double complex m, zn, znm1, save, perm                                    
      double complex an(NDn), bn(NDn), D(NDn)                                   
      dimension psi(0:NDn), chi(0:NDn)                                          
      perm = 1.D0/m                                                             
      perx = 1.D0/x                                                             
      xn   = 0.D0                                                               
      do 100 n=1, nmax                                                          
          zn   = dcmplx( psi(n),   chi(n))                                      
          znm1 = dcmplx( psi(n-1), chi(n-1))                                    
          xn   = dble(n)*perx                                                   
          save = D(n)*perm+xn                                                   
          an(n)= (save*psi(n)-psi(n-1)) / (save*zn-znm1)                        
          save = m*D(n)+xn                                                      
          bn(n)= (save*psi(n)-psi(n-1)) / (save*zn-znm1)                        
  100 continue                                                                  
      return                                                                    
      end                                                                       
c                                                                               
c                                                                               
      subroutine pitau(u,nmax,pi,tau)                                           
c     ***********************************************************               
c     calculates pi,n(u) and tau,n(u) with upward recursion                     
c     ***********************************************************               
      implicit double precision (a-h,o-z)                                       
      dimension pi(nmax),tau(nmax)                                              
c                                                                               
      pi(1) = 1.D0                                                              
      pi(2) = 3.D0*u                                                            
      delta = 3.D0*u*u-1.d0                                                     
      tau(1)= u                                                                 
      tau(2)= 2.D0*delta-1.d0                                                   
                                                                                
      do 10 n=2, nmax-1                                                         
          pi(n+1) = dble(n+1)/dble(n)*delta + u*pi(n)                           
          delta   = u*pi(n+1) - pi(n)                                           
          tau(n+1)= dble(n+1)*delta - pi(n)                                     
   10 continue                                                                  
      return                                                                    
      end                                                                       
                                                                                
                                                                                
      subroutine devel(ncoef,nangle,u,w,F,coefs)                                
************************************************************************        
*  Calculate the expansion coefficients of the scattering matrix in    *        
*  generalized spherical functions by numerical integration over the   *        
*  scattering angle.                                                   *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      parameter( NDcoef=20000, NDang=20000 )                                    
      dimension u(NDang),w(NDang),F(4,NDang)                                    
      dimension coefs(4,4,0:NDcoef), P00(NDang,2), P02(NDang,2)                 
     +                             , P22(NDang,2), P2m2(NDang,2)                
************************************************************************        
*  Initialization                                                      *        
************************************************************************        
      qroot6 = -0.25D0*dsqrt(6.D0)                                              
      do 20 j=0,NDcoef                                                          
          do 20 i=1,4                                                           
              do 20 ii=1,4                                                      
                  coefs(ii,i,j)=0.D0                                            
   20         continue                                                          
   30     continue                                                              
   40 continue                                                                  
************************************************************************        
*  Multiply the scattering matrix F with the weights w for all angles  *        
************************************************************************        
      do 60 k=1,4                                                               
          do 50 i=1, nangle                                                     
              F(k,i) = w(i)*F(k,i)                                              
   50     continue                                                              
   60 continue                                                                  
************************************************************************        
*  Start loop over the coefficient index l                             *        
************************************************************************        
      lnew = 1                                                                  
      lold = 2                                                                  
                                                                                
      do 70 l=0, ncoef                                                          
               if (l .eq. 0) then                                               
              do 80 i=1, nangle                                                 
                  P00(i,lold) = 1.D0                                            
                  P00(i,lnew) = 0.D0                                            
                  P02(i,lold) = 0.D0                                            
                  P22(i,lold) = 0.D0                                            
                  P2m2(i,lold)= 0.D0                                            
                  P02(i,lnew) = 0.D0                                            
                  P22(i,lnew) = 0.D0                                            
                  P2m2(i,lnew)= 0.D0                                            
   80         continue                                                          
          else                                                                  
              fac1 = (2.D0*l-1.d0)/dble(l)                                      
              fac2 = dble(l-1.d0)/dble(l)                                       
              do 90 i=1, nangle                                                 
                  P00(i,lold) = fac1*u(i)*P00(i,lnew) - fac2*P00(i,lold)        
   90         continue                                                          
          endif                                                                 
          if (l .eq. 2) then                                                    
              do 100 i=1, nangle                                                
                  P02(i,lold) = qroot6*(1.D0-u(i)*u(i))                         
                  P22(i,lold) = 0.25D0*(1.D0+u(i))*(1.D0+u(i))                  
                  P2m2(i,lold)= 0.25D0*(1.D0-u(i))*(1.D0-u(i))                  
                  P02(i,lnew) = 0.D0                                            
                  P22(i,lnew) = 0.D0                                            
                  P2m2(i,lnew)= 0.D0                                            
  100         continue                                                          
              sql41 = 0.D0                                                      
          else if (l .gt. 2) then                                               
              sql4  = sql41                                                     
              sql41 = dsqrt(dble(l*l)-4.d0)                                     
              twol1 = 2.D0*dble(l)-1.d0                                         
              tmp1  = twol1/sql41                                               
              tmp2  = sql4/sql41                                                
              denom = (dble(l)-1.d0)*(dble(l*l)-4.d0)                           
              fac1  = twol1*(dble(l)-1.d0)*dble(l)/denom                        
              fac2  = 4.D0*twol1/denom                                          
              fac3  = dble(l)*((dble(l)-1.d0)*(dble(l)-1.d0)-4.d0)/denom        
              do 110 i=1, nangle                                                
                  P02(i,lold) = tmp1*u(i)*P02(i,lnew) - tmp2*P02(i,lold)        
                  P22(i,lold) = (fac1*u(i)-fac2)*P22(i,lnew)                    
     +                                                - fac3*P22(i,lold)        
                  P2m2(i,lold)= (fac1*u(i)+fac2)*P2m2(i,lnew)                   
     +                                               - fac3*P2m2(i,lold)        
  110         continue                                                          
          endif                                                                 
          itmp = lnew                                                           
          lnew = lold                                                           
          lold = itmp                                                           
          alfap = 0.D0                                                          
          alfam = 0.D0                                                          
          do 120 i=1, nangle                                                    
              coefs(1,1,l) = coefs(1,1,l) + P00(i,lnew)*F(1,i)                  
              alfap = alfap + P22(i,lnew)*(F(1,i)+F(3,i))                       
              alfam = alfam + P2m2(i,lnew)*(F(1,i)-F(3,i))                      
              coefs(4,4,l) = coefs(4,4,l) + P00(i,lnew)*F(3,i)                  
              coefs(1,2,l) = coefs(1,2,l) + P02(i,lnew)*F(2,i)                  
              coefs(3,4,l) = coefs(3,4,l) + P02(i,lnew)*F(4,i)                  
  120     continue                                                              
          fl = dble(l)+0.5D0                                                    
          coefs(1,1,l) =  fl*coefs(1,1,l)                                       
          coefs(2,2,l) =  fl*0.5D0*(alfap+alfam)                                
          coefs(3,3,l) =  fl*0.5D0*(alfap-alfam)                                
          coefs(4,4,l) =  fl*coefs(4,4,l)                                       
          coefs(1,2,l) =  fl*coefs(1,2,l)                                       
          coefs(3,4,l) =  fl*coefs(3,4,l)                                       
          coefs(2,1,l) =     coefs(1,2,l)                                       
          coefs(4,3,l) =    -coefs(3,4,l)                                       
   70 continue                                                                  
************************************************************************        
*     Remove the weight factor from the scattering matrix              *        
************************************************************************        
      do 140 k=1, 4                                                             
          do 130 i=1, nangle                                                    
              F(k,i) = F(k,i)/w(i)                                              
  130     continue                                                              
  140 continue                                                                  
      return                                                                    
      end                                                                       
c                                                                               
c                                                                               
      subroutine gauleg(ndim,ngauss,a,b,x,w)                                    
************************************************************************        
*   Gauss-Legendre quadrature abscissas and weights                    *        
************************************************************************        
      implicit double precision (a-h,o-z)                                       
      parameter( eps = 1.d-14 )                                                 
      double precision x(ndim), w(ndim)                                         
      double precision a,b,xm,xl,z,p1,p2,p3,pp,z1,pi                            
      pi=4.D0*datan(1.D0)                                                       
      m=(ngauss+1)/2                                                            
      xm=0.5D0*(a+b)                                                            
      xl=0.5D0*(b-a)                                                            
      do 12 i=1,m                                                               
          z= dcos(pi*(dble(i)-0.25D0)/(dble(ngauss)+0.5D0))                     
    1     continue                                                              
              p1=1.D0                                                           
              p2=0.D0                                                           
              do 11 j=1,ngauss                                                  
                  p3= p2                                                        
                  p2= p1                                                        
                  p1=((dble(2*j)-1.d0)*z*p2-(dble(j)-1.d0)*p3)/dble(j)          
   11         continue                                                          
              pp=ngauss*(z*p1-p2)/(z*z-1.d0)                                    
              z1= z                                                             
              z= z1-p1/pp                                                       
          if (dabs(z-z1) .gt. eps) goto 1                                       
          x(i)= xm-xl*z                                                         
          x(ngauss+1-i)= xm+xl*z                                                
          w(i)=2.D0*xl/((1.D0-z*z)*pp*pp)                                       
          w(ngauss+1-i)= w(i)                                                   
   12 continue                                                                  
      return                                                                    
      end                                                                       
                                                                                
      subroutine expand(ncoef,nangle,coefs,u,F,thmin,thmax,step)                
c     ***********************************************************               
      implicit double precision (a-h,o-z)                                       
      parameter( pi=3.141592653589793238462643D0, radfac= pi/180.D0 )           
      parameter( NDcoef=20000, NDang=20000 )                                    
      dimension u(NDang),F(4,NDang)                                             
      dimension coefs(4,4,0:NDcoef), P00(NDang,2), P02(NDang,2)                 
c                                                                               
      do 10 i=1, nangle                                                         
          u(i) = dcos(radfac*(thmin+dble(i-1)*step))                            
   10 continue                                                                  
      qroot6 = -0.25D0*dsqrt(6.D0)                                              
      do 30 k=1,4                                                               
          do 20 i=1, nangle                                                     
              F(k,i) = 0.D0                                                     
   20     continue                                                              
   30 continue                                                                  
      lnew = 1                                                                  
      lold = 2                                                                  
      do 90 l=0, ncoef                                                          
               if (l .eq. 0) then                                               
              do 40 i=1, nangle                                                 
                  P00(i,lold) = 1.D0                                            
                  P00(i,lnew) = 0.D0                                            
                  P02(i,lold) = 0.D0                                            
                  P02(i,lnew) = 0.D0                                            
   40         continue                                                          
          else                                                                  
              fac1 = (2.D0*dble(l)-1.d0)/dble(l)                                
              fac2 = (dble(l)-1.d0)/dble(l)                                     
              do 50 i=1, nangle                                                 
                  P00(i,lold) = fac1*u(i)*P00(i,lnew) - fac2*P00(i,lold)        
   50         continue                                                          
          endif                                                                 
          if (l .eq. 2) then                                                    
              do 60 i=1, nangle                                                 
                  P02(i,lold) = qroot6*(1.D0-u(i)*u(i))                         
                  P02(i,lnew) = 0.D0                                            
   60         continue                                                          
              sql41 = 0.D0                                                      
          else if (l .gt. 2) then                                               
              sql4  = sql41                                                     
              sql41 = dsqrt(dble(l*l)-4.d0)                                     
              tmp1  = (2.D0*dble(l)-1.d0)/sql41                                 
              tmp2  = sql4/sql41                                                
              do 70 i=1, nangle                                                 
                  P02(i,lold) = tmp1*u(i)*P02(i,lnew) - tmp2*P02(i,lold)        
   70         continue                                                          
          endif                                                                 
          itmp = lnew                                                           
          lnew = lold                                                           
          lold = itmp                                                           
          do 80 i=1, nangle                                                     
              F(1,i) = F(1,i) + coefs(1,1,l)*P00(i,lnew)                        
              F(2,i) = F(2,i) + coefs(1,2,l)*P02(i,lnew)                        
              F(3,i) = F(3,i) + coefs(4,4,l)*P00(i,lnew)                        
              F(4,i) = F(4,i) + coefs(3,4,l)*P02(i,lnew)                        
   80     continue                                                              
   90 continue                                                                  
      return                                                                    
      end                                                                       
