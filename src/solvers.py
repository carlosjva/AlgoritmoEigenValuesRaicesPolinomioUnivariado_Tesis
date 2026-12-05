#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec 20 16:54:35 2024

@author: kaliche
"""

import numpy as np
import mpmath
from mpmath import mp, fp, mpf, fabs
import matplotlib.pyplot as plt
import pandas as pd

#%%
import logging


def horner_mpmath(polynomial_coefficients, x, precision_digits):
    # Regla de horner_mpmath.  Evalúa el polinomio P en el punto s
    # Entrada   P --- Arreglo que representa los coeficientes del polinomio
    #                 El primer elemento debe ser 1, para que sea mónico
    #                 Viene en formato ordinario.
    #           x --- Punto en el cual se quiere calcular el polinomio
    #                 Viene en formato mp
    # Salida    q --- valor de salida, en formato mp
    mp.dps = precision_digits
    n = len(polynomial_coefficients)

    px = mp.mpc(polynomial_coefficients[0] * x + polynomial_coefficients[1])
    #with open('debugging.txt','a') as f:
    #    f.write(str(px)+'\n')
    for k in list(range(2, n)):
        px = mp.mpc(x*px + polynomial_coefficients[k])
    #    with open('debugging.txt','a') as f:
    #        f.write(str(px)+'\n')
        #print(px)
    return px


def derivative_coefficients_from_polynomial(polynomial_coefficient):
    polynomial_order = len(polynomial_coefficient)-1
    coeff_shifted = polynomial_coefficient[:-1]
    derivative_multiplication = mp.arange(1,polynomial_order+1)[::-1]

    coeff_derivative = [a*b for a, b in zip(coeff_shifted, derivative_multiplication)]
    return(coeff_derivative)

def newton_raphson_method_horner_mpmath(coeff_to_use_to_solve_roots_mpmath,
                      coeff_derivative_to_use_to_solve_roots_mpmath,
                      x0,
                      iteration_count_nr_max,
                      newton_raphson_tolerance,
                      precision_digits):
    """
    INPUT
    coeff_to_use_to_solve_roots_mpmath: List with the coefficients of the polynomial to evalualte
    coeff_derivative_to_use_to_solve_roots_mpmath: List with the  coefficients of the polynomial derivative to evalualte
    x0: Initial approximation
    iteration_count_nr_max: Max count of iterations in the Newton Raphson approximation
    newton_raphson_tolerance: Tolerance to stop the iteration
    precision_digits: Number of digits to use in the MPMath library functions
    """
    iteration_count_nr = 0
    x_n = x0
    difference_iterations = newton_raphson_tolerance + 1 # Just to make the first iteration
    while iteration_count_nr <= iteration_count_nr_max and difference_iterations >= newton_raphson_tolerance:
        numerator = horner_mpmath(coeff_to_use_to_solve_roots_mpmath, x_n, precision_digits)
        denominator = horner_mpmath(coeff_derivative_to_use_to_solve_roots_mpmath, x_n, precision_digits)
        x_n_plus_one = x_n - numerator/denominator
        difference_iterations = mp.fabs(x_n_plus_one-x_n)
        iteration_count_nr += 1

    return x_n_plus_one

   
def companion(P):
    # Método para construir la matriz compañera de Frobenius
    # Entrada       P --- arreglo con los coeficientes del polinomio.  Debe recibir el polinomio en formato ordinario,
    #                     para poder permitirle a numpy construir la matriz compañera.
    # Salida        C --- Matriz compañera
    # Primer se hace con numpy, luego se convierte a formato regular de python, y por último se convierte en mp
    C = np.polynomial.polynomial.polycompanion(np.flip(P)) # Numpy
    C = np.transpose(C)
    C.tolist() # Array de Python
    C = mp.matrix(C) # A mp
    return C

def LagrangeCoefficients(coeff,S,d):
    mp.dps = d
    n = len(S)
    L = mp.zeros(n)
    for i in range(n):
        deno = mp.mpf(1)
        for j in range(n):
            if i != j:
                deno = deno * (S[i] - S[j])
        nume = horner_mpmath(coeff, S[i], d)
        L[:,i] = nume/deno
    return L

def AbsDistance(a, b):
    # a,b vectors of the same size
    m_one = mp.zeros(len(a), 1)
    m_two = mp.zeros(len(b), 1)
    n = len(a)
    for j in range(n):
        m_one[j] = min(abs(a[j] - b))
        m_two[j] = min(abs(a-b[j]))
    d = max(max(m_one), max(m_two))
    return d

def companion2(coeff, d):
    mp.dps = d
    n = len(coeff)
    C= mp.zeros(n-1, n-1)
    for i in list(range(0, n-2)):
        C[i, i + 1] = mp.mpf(1)
    for i in list(range(0, n-1)):
        C[n-2, i] = mp.mpf(-coeff[-(i+1)])
    return C

def sympy_matrix_to_mpmath_matrix(sympy_matrix):
    
    shape_rows = sympy_matrix.shape[0]
    shape_cols = sympy_matrix.shape[1]
    
    mpmath_matrix = mp.zeros(shape_rows,shape_cols)
    for i in range(shape_rows):
        for j in range(shape_cols):
            mpmath_matrix[i,j] = sympy_matrix[i,j]
    return mpmath_matrix


class CircleObject:
    def __init__(self, solution, newton_radius):
        pass
        self.solution =  solution
        self.newton_radius = newton_radius
        self.newton_condition_number = None # To be defined later
        self.newton_condition_flag = None # To be defined later
        self.super_converged = 0 # To be defined later

def newton_disks_generator_from_only_solutions_first(S, 
                           coeff_to_use_to_solve_roots_mpmath,
                           coeff_derivative_to_use_to_solve_roots_mpmath,
                           n_degree,
                           precision_digits):
    """
    Parameters
    ----------
    S : Type: List
        List with the approximate solutions.
    coeffs : List
        Coefficients of the polynomial
    n_degree: Integer
        Degree of the polynomial    
    precision_digits:
        Precision digits to use with the MPMath library
    Returns
    -------
    A list with CircleObject type data of the approximate solutions

    """
    newton_circles_list = []

    for si in S:
        numerator = mp.fabs(horner_mpmath(coeff_to_use_to_solve_roots_mpmath, si, precision_digits))
        denominator = mp.fabs(horner_mpmath(coeff_derivative_to_use_to_solve_roots_mpmath, si, precision_digits))
             
        newton_radius = n_degree*numerator/denominator
        
        newton_circle = CircleObject(si, newton_radius)
        
        newton_circles_list.append(newton_circle)
    
    return(newton_circles_list)

def solutions_apply_newton_raphson(solutions_List,
                                   coeff_to_use_to_solve_roots_mpmath,
                                   coeff_derivative_to_use_to_solve_roots_mpmath,
                                   n_degree,
                                   iteration_count_nr_max,
                                   newton_raphson_tolerance,
                                   precision_digits):

    for sol in solutions_List:
        # First check if the already newton condition has already passed through a Newton Raphson Method
        # If yes, continue with the iteration
        if sol.super_converged == 1:
            continue
        # If not, check if it has already converged
        # Apply the Newton Raphson and update the Newton Radius
        if sol.newton_condition_flag == 1 :
            sol.solution = newton_raphson_method_horner_mpmath(coeff_to_use_to_solve_roots_mpmath=coeff_to_use_to_solve_roots_mpmath,
                                                                coeff_derivative_to_use_to_solve_roots_mpmath=coeff_derivative_to_use_to_solve_roots_mpmath,
                                                                x0=sol.solution,
                                                                iteration_count_nr_max=iteration_count_nr_max,
                                                                newton_raphson_tolerance=newton_raphson_tolerance,
                                                                precision_digits=precision_digits)
            sol.super_converged = 1
        
            numerator = mp.fabs(horner_mpmath(coeff_to_use_to_solve_roots_mpmath,
                                                    sol.solution,
                                                    precision_digits))
            denominator = mp.fabs(horner_mpmath(coeff_derivative_to_use_to_solve_roots_mpmath,
                                                        sol.solution,
                                                        precision_digits))
                    
            newton_radius_temp = n_degree*numerator/denominator

            sol.newton_radius = newton_radius_temp

    return solutions_List

def solutions_update_newton_radius(solutions_List,
                                   coeff_to_use_to_solve_roots_mpmath,
                                   coeff_derivative_to_use_to_solve_roots_mpmath,
                                   n_degree,
                                   precision_digits):
    
    ## Update the new solutions Newton Radius to check for possible new converge
    for si in solutions_List:
        if si.super_converged == 1:
            continue
            ## Avoid checking the already converged solutions
        numerator = mp.fabs(horner_mpmath(coeff_to_use_to_solve_roots_mpmath,
                                                si.solution,
                                                precision_digits))
        denominator = mp.fabs(horner_mpmath(coeff_derivative_to_use_to_solve_roots_mpmath,
                                                    si.solution,
                                                    precision_digits))
                
        newton_radius_temp = n_degree*numerator/denominator

        si.newton_radius = newton_radius_temp

    return solutions_List

def solutions_generate_newton_condition(solutions_List,
                                        n_degree):
    
    ## Generate the Newton Condition Flag
    for i in range(len(solutions_List)):
        if solutions_List[i].super_converged == 1:
            continue
            ## Avoid checking the already converged solutions

        numerator = (solutions_List[i].newton_radius)*(n_degree - 1)
        denominator_list = []
        for j in range(len(solutions_List)):
            if i != j:
                temp_den = fabs(solutions_List[j].solution - solutions_List[i].solution) - solutions_List[i].solution - solutions_List[j].solution
                temp_den = fabs(temp_den)
                denominator_list.append(temp_den)
        
        # The min function from Python works here
        minimum_denominator = min(denominator_list)

        # Appending in the list after getting the minimum
        solutions_List[i].newton_condition_number = np.float64(numerator/minimum_denominator)
        
        # Checking the theta_i = 1/3 condition
        solutions_List[i].newton_condition_flag = 1 if solutions_List[i].newton_condition_number < mpf(1)/mpf(3) else 0

    
    return(solutions_List)

#%%
def MLC(coeff_to_use_to_solve_roots_mpmath,
        solutions_nonConv_and_Conv,
        solutions_nonConverged_list,
        precision_digits):
    """
    INPUT:
        coeff_to_use_to_solve_roots_mpmath: List of coefficients of the polynomial to obtain the roots with mpmath numbers
        S: List of Non Converged and Converged Roots
        nonConv: List of Non Converged Roots
        precision_digits: Number of digits of precision to use with the mpmath library
    """
    m = len(solutions_nonConv_and_Conv)
    n = len(solutions_nonConverged_list)

    ## Create the nxn matrix
    ModLagrangeCoeff = mpmath.matrix(n,n)

    for i in range(n):
        deno = mp.mpc(1)
        for j in range(m):
            if i!=j:
                deno = deno*(solutions_nonConverged_list[i]-solutions_nonConv_and_Conv[j])
        nume =  horner_mpmath(coeff_to_use_to_solve_roots_mpmath,
                                      solutions_nonConverged_list[i],
                                      precision_digits)
        ModLagrangeCoeff[:,i] = nume/deno
    return ModLagrangeCoeff


def shiftedInversePowerMethod(S, L, z, x, eps):

    n = len(L)
    #Iden = mp.eye(n)
    #ones = mp.ones(n)
    flag = 0

    # Making g for (D - z I) g = Ones
    # The direct solution is dividing the coefficients as it is already diagonal
    # and every other coeff in the Ones vector is a 1.
    g = [1/(S[i] - z) for i in range(n)]

    u = [x[i]*g[i] for i in range(n)]

    tau = 0
    sigma = 0

    for i in range(n):
        tau = tau + L[i]*g[i]
        sigma = sigma + L[i]*u[i]

    if abs(tau-1) < eps:
        flag = 1

    y = [u[i] + sigma*g[i]/(1-tau) for i in range(n)]

    return(y,flag)



def EV(S_original, L_original, tol, maxiter, eps):

    n = len(S_original)
    ev = [None]*n
    S = S_original.copy()
    L = L_original.copy()

    for j in range(n,0,-1):
        if fabs(L[j-1]) > fabs(S[j-1]):
            z = S[j-1] * (1 + tol)
            v = [0]*j
            v[-1] = 1              
        else:
            z = S[j-1] - L[j-1]
            v = [0]*j
            for i in range(1, j+1):
                v[i-1] = (S[j-1] - z) / (S[i-1] - z)

        cont = 0
        error = 1

        while(error > tol and cont < maxiter):
            # For debugging.
            #print(f"error: {error}, cont: {cont}")
            cont = cont + 1
            (y, flag) = shiftedInversePowerMethod(S[:j], L[:j], z, v, eps)
            if flag == False:
                deno = 0
                for i in range(j):
                    deno = deno + L[i] * y[i]
                zNew = S[j-1] - deno/y[j-1]
            else:
                zNew = z
            error = abs(zNew-z)
            z = zNew

        ev[n-j] = z

        list_for_minimum = [abs(Si-z) + 2 * abs(abs(Si)-abs(z)) for Si in S]
        position_min = list_for_minimum.index(min(list_for_minimum))

        aux2 = S[position_min]
        S[position_min] = S[j-1]
        aux = L[position_min]
        L[position_min] = L[j-1]

        L[j-1] = aux
        S[j-1] = aux2

        for i in range(j-2):
            L[i] = L[i]*(S[i]-S[j-1])/(S[i]-z)

        S = S[:j-1]
        L = L[:j-1]

    return ev


def plot_newton_circles(newton_circles_list):
    fig, ax = plt.subplots()  
    ax.grid()
    for circle in newton_circles_list:
        x_position = circle.center.real
        y_position = circle.center.imag
        radius_circle = circle.radius
        ## inside
        ax.add_patch(plt.Circle((x_position, y_position), 
                                radius_circle, 
                                facecolor = '#808080', 
                                alpha=0.3,
                                linewidth=2
                                ))
        ## Circunference
        ax.add_patch(plt.Circle((x_position, y_position), 
                            radius_circle, 
                            edgecolor = 'k',
                            facecolor = 'none', 
                            linewidth=1
                            ))
        ax.plot(x_position, y_position, marker = '*', #color = 'k', 
                markersize = 7)
        ax.axis('equal')


def plot_newton_circles_from_df(solutions_to_plot_newton_disks_df,
                                filepaths_for_plots_of_solutions,
                                title_for_plot,
                                figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid()
    ax.set_xlabel("Real Part")
    ax.set_ylabel("Imaginary Part")
    ax.set_title(title_for_plot)
    
    for index, row in solutions_to_plot_newton_disks_df.iterrows():
        x_position = row['root_real_part']
        y_position = row['root_imag_part']
        radius_circle = row['radius_newton_disk']
        #isolated_disk_flag = row['isolated_disk_flag']
        
        newton_condition_flag = row['newton_condition_flag']
        
        color_isolated_function = lambda x: '#00949A' if x == 1 else '#FF8000'
        color_isolated = color_isolated_function(newton_condition_flag)
        
        ## inside
        ax.add_patch(plt.Circle((x_position, y_position), 
                                radius_circle, 
                                facecolor = '#808080', 
                                alpha=0.3,
                                linewidth=2,
                                ))
        ## Circunference
        ax.add_patch(plt.Circle((x_position, y_position), 
                            radius_circle, 
                            edgecolor = 'k',
                            facecolor = 'none', 
                            linewidth=1
                            ))
        ax.plot(x_position, y_position, marker = '*', 
                color = color_isolated, 
                markersize = 7)
        ax.axis('equal')
    plt.savefig(filepaths_for_plots_of_solutions+".png")
    plt.savefig(filepaths_for_plots_of_solutions+".svg")
    plt.savefig(filepaths_for_plots_of_solutions+".pdf")
    return ax
        
    

def save_solutions_to_file(filename ,iteration_number, execution_time, S):
    
    ## Pass everything to string to save in csv file
    solutions_string = list(map(str,S))
    
    ## Writing in the list the order of the data
    list_for_file_saving = [str(iteration_number),str(execution_time)] + solutions_string
    
    ## Joining for CSV
    text_for_file_saving = ",".join(list_for_file_saving )
    
    ## Saving to file.
    with open(filename, 'a') as f:
        f.write(text_for_file_saving)
        f.write("\n")
 
def CircleIntersection(solutions, circles_list):
    number_circles = len(circles_list)
    intersection_matrix = np.zeros([number_circles,number_circles])


    for i in range(number_circles-1):
        for j in range(i+1, number_circles):
            circle_i = circles_list[i]
            circle_j = circles_list[j]
            
            distance_between_centers_squared = (circle_i.solution.real - circle_j.solution.real)**2 + (circle_i.solution.imag - circle_j.solution.imag)**2 
            distance_between_centers = mp.sqrt(distance_between_centers_squared)
            
            sum_radius = circle_i.newton_radius + circle_j.newton_radius
            if  distance_between_centers <= sum_radius:
                intersection_matrix[i,j] = 1


    intersection_matrix = intersection_matrix.T ## This is just preference

    np.where(intersection_matrix == 1)

    all_circles_tags = set(np.arange(number_circles).tolist())

    circle_tagging_1, circle_tagging_2 = np.where(intersection_matrix == 1)
    circle_tagging_1 = set(circle_tagging_1)
    circle_tagging_2= set(circle_tagging_2)

    circle_tagging_insersection_set = circle_tagging_1.union(circle_tagging_2)
    circle_tagging_isolated_set = all_circles_tags.difference(circle_tagging_insersection_set)

    #%%
    circle_tagging_insersection_list = list(circle_tagging_insersection_set)
    circle_tagging_isolated_list = list(circle_tagging_isolated_set)


    #%%
    isolated_roots = [solutions[isolate_index] for isolate_index in circle_tagging_isolated_list]
    intersection_roots = [solutions[intersection_index] for intersection_index in circle_tagging_insersection_list]
    
    return circle_tagging_isolated_list, circle_tagging_insersection_list, isolated_roots, intersection_roots

def get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                  iteration_number,
                                  execution_time,
                                  solutions,
                                  coeff_to_use_to_solve_roots_mpmath,
                                  coeff_derivative_to_use_to_solve_roots_mpmath,
                                  c_shift,
                                  n_degree,
                                  precision_digits):
    
    ## Append into the DataFrame
    solution_for_special_polynomial_list = solutions.copy()
    
    root_nth_stringlist = [f"root_{i}" for i in range(n_degree)]
    root_nth_number = [i for i in range(n_degree)]
    
    solution_for_special_polynomial_real_part_list = [np.float64(x.real) for x in solution_for_special_polynomial_list]
    solution_for_special_polynomial_imag_part_list = [np.float64(x.imag) for x in solution_for_special_polynomial_list]
    
    special_polynomial_solutions_circles = newton_disks_generator_from_only_solutions_first(solution_for_special_polynomial_list, 
                                                 coeff_to_use_to_solve_roots_mpmath, 
                                                 coeff_derivative_to_use_to_solve_roots_mpmath,
                                                 n_degree, 
                                                 precision_digits)  
    

    
    
    radius_newton_disk_list = [np.float64(x.newton_radius) for x in special_polynomial_solutions_circles]
    
    
    ## This is for the newton isolated without the 1/3 condition
    circle_tagging_isolated_list, circle_tagging_insersection_list, _, _  =  CircleIntersection(solutions=solution_for_special_polynomial_list, 
                                                                                                circles_list=special_polynomial_solutions_circles)
    
    
    logging.info(f"Generating first Newton Condition Flags")
    special_polynomial_solutions_circles = solutions_generate_newton_condition(special_polynomial_solutions_circles,
                                        n_degree)

    newton_condition_for_each_solution = [x.newton_condition_number for x in special_polynomial_solutions_circles]
    newton_condition_for_each_solution_flag = [x.newton_condition_flag for x in special_polynomial_solutions_circles]

    ## Append to the dataframe of solutions
    temp_df = pd.DataFrame({"special_polynomial":special_polynomial_string,
                            "iteration_number":iteration_number,
                            "MLC_iteration":0,
                            "root_nth": root_nth_stringlist,
                            "root_nth_number":root_nth_number,
                            "time":execution_time,
                            "c_shift":c_shift,
                            "root":solution_for_special_polynomial_list,
                            "root_real_part":solution_for_special_polynomial_real_part_list,
                            "root_imag_part":solution_for_special_polynomial_imag_part_list,
                            "radius_newton_disk":radius_newton_disk_list,
                            "isolated_disk_flag":np.nan, # To be defined in the next line
                            "newton_condition": newton_condition_for_each_solution,
                            "newton_condition_flag":newton_condition_for_each_solution_flag,
                            "precision_digits":precision_digits})

    # Setting the isolated disk here
    temp_df['isolated_disk_flag'] =  temp_df['root_nth_number'].apply(lambda x: 1 if x in circle_tagging_isolated_list else 0)
    
    return temp_df
    