#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 20 16:40:42 2024

@author: kaliche
"""

## /home/kaliche/Desktop/current_projects/proyecto_con_esteban_y_rafa/carlos/clean

import sympy
import numpy as np


def make_poly_from_roots(roots_np):
    # https://stackoverflow.com/questions/54499293/how-to-find-polynomial-for-the-given-roots-with-sympy-python
    x = sympy.Symbol('x')

    whole =1
    for root in roots_np:
        whole *=(x-root)
    polynomial_from_known_roots = whole.expand()

    polynomial_from_known_roots_polysympy = sympy.Poly(polynomial_from_known_roots)
    polynomial_from_known_roots_polysympy_coeffs = polynomial_from_known_roots_polysympy.all_coeffs()

    return polynomial_from_known_roots_polysympy_coeffs


def shift_polynomial_from_coeff_func(polynomial_coefficients_list,
                                     c_displacement=None):
    """
    Input: 
        polynomial_coefficients_list: A list of the coefficients of a polynomial
        c: Shift to be done in the polynomial (Default: None, do c = -p_{n-1}/n_degree)
    Output: A list of the coefficients of the polynomial shifted
    """
    x_sym = sympy.Symbol('x')
    n_sym = sympy.Symbol("n", integer=True)

    n_degree = len(polynomial_coefficients_list)-1

    polynomial_sympy = 0


    # Here we transform to a Sympy x expression
    for (i, coeff) in enumerate(polynomial_coefficients_list):
        n_sym = sympy.Integer(n_degree-i)
        polynomial_sympy += coeff*sympy.Pow(x_sym,n_sym)
        
    if c_displacement is None:    
        c_official = -1*polynomial_coefficients_list[1]/n_degree


    polynomial_shifted_sympy = polynomial_sympy.subs(x_sym,x_sym+c_official).expand()

    polynomial_shifted_coeff_list = sympy.Poly(polynomial_shifted_sympy).all_coeffs()
    
    return (polynomial_shifted_coeff_list, c_official)


def derivative_coefficients_from_polynomial_sympy(polynomial_coefficients_list):
    """
    INPUT: Sympy coefficients of a polynomial
    OUTPUT: Sympy coefficientes of the derivative of a polynomial
    """
    polynomial_order = len(polynomial_coefficients_list)-1
    coeff_shifted = polynomial_coefficients_list[:-1]
    derivative_multiplication = np.arange(1,polynomial_order+1)[::-1]

    coeff_derivative = [a*b for a, b in zip(coeff_shifted, derivative_multiplication)]
    return(coeff_derivative)


def wilkinson_polynomial_sympy(m,c):
    # Función para regresar el polinomo de wilkinson
    # Entrada       n --- grado del polinomio
    # Salida        p --- arreglo con los coeficientes del polinomio
    #
    x = sympy.Symbol("x")
    n = sympy.Symbol("n", integer=True)
    wilkinson_poly = sympy.Product((x + c - n), (n, 1, m))
    wilkinson_poly_expanded = sympy.expand((wilkinson_poly).simplify())
    
    wilkinson_expanded_polysympy = sympy.Poly(wilkinson_poly_expanded)
    wilkinson_expanded_polysympy_coeffs = wilkinson_expanded_polysympy.all_coeffs()
    #wilkinson_expanded_polysympy_coeffs = list(map(lambda y: mpf(y), wilkinson_expanded_polysympy_coeffs))
    
    return (wilkinson_expanded_polysympy_coeffs, wilkinson_poly_expanded)



def mandelbrot_polynomial_sympy(i):
    x = sympy.Symbol("x")
    one = sympy.Integer(1)
    mandelbrot_poly = one
    k = 0
    while k < i:
        mandelbrot_poly = x * (mandelbrot_poly** 2) + one
        k += 1
    mandelbrot_expanded = sympy.expand(mandelbrot_poly)
    
    mandelbrot_expanded_poly = sympy.Poly(mandelbrot_expanded)
    mandelbrot_expanded_poly_coeff = mandelbrot_expanded_poly.all_coeffs()
    #mandelbrot_expanded_poly_coeff_normal_integer = list(map(lambda y: mpf(y),mandelbrot_expanded_poly_coeff))    
    
    return (mandelbrot_expanded_poly_coeff, mandelbrot_poly)


def spiral_polynomial_sympy(p):
    x = sympy.Symbol("x")
    one = sympy.Integer(1)
    a = sympy.Integer(1) + sympy.I / sympy.Integer(10)

    # Base factor: (x + 1)
    base = x + one

    spiral_poly = one
    prec = 250

    # Calculate sum_{l=0}^{p-1} a^l

    for k in range(1, p):
        #a_power = a**k 
        a_power = (sympy.Integer(1) +  sympy.I * sympy.Rational(1,10))**k
        #print("a_power", a_power)

        # The actual factor for each iteration k
        factor = x - a_power
        #print("factor", factor)

        # Construct the product: (x + 1) * factor
        spiral_poly = (spiral_poly)  * (factor)
        #print("spiral_poly", spiral_poly)

    # Convert to Poly explicitly over variable x
    spiral_expanded_poly = sympy.Poly(spiral_poly, x)

    # Extract coefficients
    spiral_expanded_poly_coeff = spiral_expanded_poly.all_coeffs()

    return (spiral_expanded_poly_coeff, spiral_poly)
   


def sierpinski_polynomial_sympy(i):
    x = sympy.Symbol("x")
    sierpinsky_poly = sympy.Array([sympy.binomial(i, k) % 2 for k in range(i+1)])


    #sierpinsky_expanded = sympy.expand(sierpinsky_poly)

    sierpinsky_expanded = sierpinsky_poly

    #sierpinsky_expanded_poly = sympy.poly(sierpinsky_expanded)

    sierpinsky_expanded_poly = sierpinsky_expanded

    #sierpinsky_expanded_poly_coeff = sierpinsky_expanded_poly.all_coeffs()

    sierpinsky_expanded_poly_coeff = sierpinsky_expanded_poly 

    return(sierpinsky_expanded_poly_coeff, sierpinsky_expanded)