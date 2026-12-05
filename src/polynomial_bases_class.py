#%%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 20 16:36:02 2024

@author: kaliche
"""

import sympy
#sympy.init_printing()

#%%
## https://dlmf.nist.gov/18.9
def general_alpha_i(i):
    return sympy.Symbol(r"\alpha_{i}".format(i=i))

def general_beta_i(i):
    return sympy.Symbol(r"\beta_{i}".format(i=i))

def general_gamma_i(i):
    return sympy.Symbol(r"\gamma_{i}".format(i=i))

def product_of_gammas_sqrt_i(i, comrade_matrix_size):
    product_of_gammas = sympy.Integer(1)   
    for j in range(i,comrade_matrix_size+1):
        product_of_gammas = product_of_gammas*general_gamma_i(j)
    product_of_gammas = sympy.Pow(product_of_gammas, sympy.Rational(1,2))
    return product_of_gammas


def companion_matrix_generator(n_degree):

    polynomial_order = n_degree 
    
    companion_matrix_size = polynomial_order
    
    companion_matrix_sympy = sympy.zeros(companion_matrix_size, companion_matrix_size)
    

    ## Setting the a_i
    for i in range(companion_matrix_size):
        companion_matrix_sympy[companion_matrix_size-1,i] =  -sympy.Symbol("a_{i}".format(i=companion_matrix_size-i))
    
    # Setting the upper off set 1 diagonal
    for i in range(companion_matrix_size-1):
        companion_matrix_sympy[i,i+1] = 1
    

    return(companion_matrix_sympy)


def comrade_matrix_generator(n_degree):

    polynomial_order = n_degree 
    
    comrade_matrix_size = polynomial_order
    
    comrade_matrix_sympy = sympy.zeros(comrade_matrix_size, comrade_matrix_size)
    

    ## Setting the a_i
    for i in range(comrade_matrix_size):
        comrade_matrix_sympy[comrade_matrix_size-1,i] = comrade_matrix_sympy[comrade_matrix_size-1,i] - sympy.Symbol("a_{i}".format(i=comrade_matrix_size-i))
    
    ## Seting the beta
    for i in range(comrade_matrix_size):
        # Displacing the beta because of Python index starting at 0
        comrade_matrix_sympy[i,i] = comrade_matrix_sympy[i,i]- general_beta_i(i+1)
    
    # Setting the upper gamma_i
    for i in range(comrade_matrix_size-1):
        comrade_matrix_sympy[i,i+1] = comrade_matrix_sympy[i,i+1] + sympy.Pow(general_gamma_i(i+2), sympy.Rational(1,2))
    
    # Setting the lower gamma_i
    for i in range(comrade_matrix_size-2):
        comrade_matrix_sympy[i+1,i] = comrade_matrix_sympy[i+1,i] + sympy.Pow(general_gamma_i(i+2), sympy.Rational(1,2))
    
    comrade_matrix_sympy[-1,-2] = comrade_matrix_sympy[-1,-2] + general_gamma_i(polynomial_order)
    
    # Dibviding by the alpha_i
    for i in range(comrade_matrix_size):
        comrade_matrix_sympy[i,:] =comrade_matrix_sympy[i,:]/general_alpha_i(i+1)
    
    #product_of_gammas_sqrt_i
    for i in range(comrade_matrix_size):
        comrade_matrix_sympy[-1,i] =comrade_matrix_sympy[-1,i]/product_of_gammas_sqrt_i(i+2,polynomial_order)
    

    return(comrade_matrix_sympy)


class StandardBase_Poly_Class:
    def __init__(self, normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = normal_base_coefficients_sym
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None

    
    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):
        
        # This is the redundant case of a identity transformation.
        self.base_change_normal_to_special_sym = sympy.eye(self.polynomial_order+1)      
        self.base_change_special_to_normal_sym = sympy.eye(self.polynomial_order+1) 


        # Everything else is commented as this is the usual code for the other polynomials.

        #base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        #for i in range(self.polynomial_order+1):
        #    
        #    poly_sympy = sympy.polys.orthopolys.standardbase_poly(n=self.polynomial_order-i, x=None, polys=False)
        #    
        #    try:
        #        poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
        #        
        #        base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
        #    except: 
        #        base_change_special_to_normal_sym[i, i] = poly_sympy
        
        #self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        #self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        #self.base_change_special_to_normal_sym = base_change_special_to_normal_sym

     
        #if calculate_change_bases_flag:
        #    base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        #
        #    self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
        #    #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_companion_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.companion_matrix_sym = companion_matrix_generator(self.polynomial_order)
        self.companion_matrix_sym_general = self.companion_matrix_sym

        for i in range(1,self.polynomial_order+1):
            self.companion_matrix_sym  = self.companion_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.companion_matrix_sym = self.companion_matrix_sym


class ChebyT_Poly_Class:
    def __init__(self, normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def chebyshevt_poly_alpha_i(self,i):
        if i==1:
            return sympy.Integer(1)
        if i>1:
            return sympy.Integer(2)

    def chebyshevt_poly_beta_i(self,i):
        return sympy.Integer(0)
        
    def chebyshevt_poly_gamma_i(self,i):
        return sympy.Integer(1)
    
    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):

        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.chebyshevt_poly(n=self.polynomial_order-i, x=None, polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
        
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym

        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.chebyshevt_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.chebyshevt_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.chebyshevt_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym
            
class ChebyU_Poly_Class:
    def __init__(self, normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def chebyshevu_poly_alpha_i(self,i):
        return sympy.Integer(2)

    def chebyshevu_poly_beta_i(self,i):
        return sympy.Integer(0)
        
    def chebyshevu_poly_gamma_i(self,i):
        return sympy.Integer(1)
    
    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):

        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.chebyshevu_poly(n=self.polynomial_order-i, x=None, polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
                
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym
        

        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.chebyshevu_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.chebyshevu_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.chebyshevu_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym
                        
class Gegenbauer_Poly_Class:
    def __init__(self, 
                 normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix,
                 a: sympy.core.numbers.Rational):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        self.a = a
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def gegenbauer_poly_alpha_i(self,i):
        return sympy.Integer(2)*(sympy.Integer(i)+self.a)/(sympy.Integer(i)+1)

    def gegenbauer_poly_beta_i(self,i):
        return sympy.Integer(0)
        
    def gegenbauer_poly_gamma_i(self,i):
        return (sympy.Integer(i)+sympy.Integer(2)*self.a - 1)/(sympy.Integer(i)+1)
    
    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):

        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.gegenbauer_poly(n=self.polynomial_order-i, a=self.a, x=None, polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
                
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym
        

        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.gegenbauer_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.gegenbauer_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.gegenbauer_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym

class Hermite_Poly_Class:
    def __init__(self, 
                 normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def hermite_poly_alpha_i(self,i):
        return sympy.Integer(2)

    def hermite_poly_beta_i(self,i):
        return sympy.Integer(0)
        
    def hermite_poly_gamma_i(self,i):
        return sympy.Integer(2)*(sympy.Integer(i) - 1)
    
            
    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):
    
        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.hermite_poly(n=self.polynomial_order-i, x=None, polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
                
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym
        
    
        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.hermite_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.hermite_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.hermite_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym

                      
class Jacobi_Poly_Class:
    def __init__(self, 
                 normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix,
                 a: sympy.core.numbers.Rational,
                 b: sympy.core.numbers.Rational):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        self.a = a
        self.b = b
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def jacobi_poly_alpha_i(self,i):
        i = sympy.Integer(i)
        return (2*(i-1)+self.a+self.b+1)*(2*(i-1)+self.a+self.b+2)/(2*(i)*((i-1)+self.a+self.b+1)  )

    def jacobi_poly_beta_i(self,i):
        i = sympy.Integer(i)
        numerator = (sympy.Pow(self.a,2)-sympy.Pow(self.b,2))*(2*(i-1)+self.a+self.b+1)
        denominator = 2*(i)*((i-1)+self.a+self.b+1)*(2*(i-1)+self.a+self.b)
        return numerator/denominator
        
    def jacobi_poly_gamma_i(self,i):
        i = sympy.Integer(i)
        numerator = ( i-1 +self.a)*(i-1 +self.b)*(2*(i-1)+self.a+self.b+2)
        denominator = (i)*((i-1)+self.a+self.b+1)*(2*(i-1)+self.a+self.b)
        return numerator/denominator
    
    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):

        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.jacobi_poly(n=self.polynomial_order-i, 
                                                            a=self.a,
                                                            b=self.b,
                                                            x=None,
                                                            polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
                
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym
        

        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.jacobi_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.jacobi_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.jacobi_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym

           
class Legendre_Poly_Class:
    def __init__(self, normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def legendre_poly_alpha_i(self,i:int):
        return (2*sympy.Integer(i)-sympy.Integer(1))/(sympy.Integer(i))

    def legendre_poly_beta_i(self,i:int):
        return sympy.Integer(0)
        
    def legendre_poly_gamma_i(self,i:int):
        return (sympy.Integer(i)-1)/(sympy.Integer(i))
    

    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):
    
        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.legendre_poly(n=self.polynomial_order-i, x=None, polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
                
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym
        
    
        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.legendre_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.legendre_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.legendre_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym
       

         
class Laguerre_Poly_Class:
    def __init__(self, normal_base_coefficients_sym: sympy.matrices.dense.MutableDenseMatrix,
                 alpha: sympy.Rational):
        
        self.normal_base_coefficients_sym = normal_base_coefficients_sym
        self.polynomial_order = normal_base_coefficients_sym.shape[0]-1
        self.special_base_coefficients = None
        self.alpha = alpha
        
        self.base_change_normal_to_special_sym = None
        self.base_change_special_to_normal_sym = None
        self.comrade_matrix_sym = None
    
    
    def laguerre_poly_alpha_i(self,i:int):
        return -1/(sympy.Integer(i))

    def laguerre_poly_beta_i(self,i:int):
        return ( 2*(sympy.Integer(i) - 1) + self.alpha + sympy.Integer(1))/(sympy.Integer(i))
        
    def laguerre_poly_gamma_i(self,i:int):
        return (sympy.Integer(i) - 1 + self.alpha)/(sympy.Integer(i))
    

    def make_base_changes_matrix_special_poly_sym(self, calculate_change_bases_flag = False):
    
        base_change_special_to_normal_sym = sympy.zeros(self.polynomial_order+1, self.polynomial_order+1)
        
        for i in range(self.polynomial_order+1):
            
            poly_sympy = sympy.polys.orthopolys.laguerre_poly(n=self.polynomial_order-i, x=None, alpha = self.alpha, polys=False)
            
            try:
                poly_coeff_order_i_sym = sympy.Poly(poly_sympy).all_coeffs()
                
                base_change_special_to_normal_sym[i:, i] = poly_coeff_order_i_sym
            except: 
                base_change_special_to_normal_sym[i, i] = poly_sympy
                
        self.special_base_coefficients = base_change_special_to_normal_sym.LUsolve(self.normal_base_coefficients_sym)
        self.base_change_special_to_normal_sym = base_change_special_to_normal_sym
                
        if calculate_change_bases_flag:
            base_change_normal_to_special_sym = base_change_special_to_normal_sym.inv(method = "LU")
        
            self.base_change_normal_to_special_sym = base_change_normal_to_special_sym
            #self.special_base_coefficients = self.base_change_normal_to_special_sym @ self.normal_base_coefficients_sym
        
    def make_comrade_matrix(self):
        
        
        self.special_base_coefficients_monic = self.special_base_coefficients/self.special_base_coefficients[0]
        
        backwards_coefficients_of_poly_monic = self.special_base_coefficients_monic.T[1:]#[::-1]
        
        self.comrade_matrix_sym = comrade_matrix_generator(self.polynomial_order)
        self.comrade_matrix_sym_general = self.comrade_matrix_sym
        
    
        for i in range(1,self.polynomial_order+1):
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\alpha_{i}".format(i=i):self.laguerre_poly_alpha_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\beta_{i}".format(i=i):self.laguerre_poly_beta_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({r"\gamma_{i}".format(i=i):self.laguerre_poly_gamma_i(i)})
            self.comrade_matrix_sym  = self.comrade_matrix_sym.subs({"a_{i}".format(i=i):backwards_coefficients_of_poly_monic[i-1]})
            
        self.comrade_matrix_sym = self.comrade_matrix_sym
       

