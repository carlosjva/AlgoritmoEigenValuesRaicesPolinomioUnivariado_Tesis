#%%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 13 19:13:06 2025

@author: kaliche
"""

#%%
import os 
import sys
import time
#%%
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
#%%
import sympy
import pandas as pd
import polynomial_bases_class as pbc
#%%
import polynomial_generator_functions as polygen
import solvers
import pickle
from mpmath import mp, fp, mpf, zeros, fabs, mpmathify
import mpmath
#%%
import plotly.express as px
import plotly.graph_objects as go

import pickle

import duckdb

#%%
import logging

#%% 
# Setting the parameters

#%%
## Precision digits
precision_digits = 32 # 2**4
mp.dps = precision_digits
newton_raphson_tolerance  = mpf('1e-20')

# Shifting of polynomial
make_shift_flag = False
c_displacement = None #If None, then the default is the center of mass


#%%
# Polynomials to use
standard_base_flag = True
chebyT_flag = True
chebyU_flag = True
gegenbauer_flag = False
hermite_flag = False
jacobi_flag = False
legendre_flag = False
laguerre_flag = False

# Calculate Condition Number
conditionNumber_flag = True
conditionNumber_p_norm = np.inf

# CPS or EV string
# Here only goes CPS or EV
cps_or_ev_string = "EV"


# Logging Flag
logging_flag = False

if cps_or_ev_string not in ["CPS","EV"]:
    print("The variable cps_or_ev_string must be 'CPS' or 'EV'.")
    sys.exit()

#%%
if 0:
    np_roots = np.arange(0,20)
    
    polynomial_name = "custom_polynomial_known_roots"

    poly_coeff_normal_base = polygen.make_poly_from_roots(np_roots)
    polynomial_in_normal_base_np = np.array([1,-0.75, 0.125,0])
    
    poly_coeff_normal_base = np.array([1, 0, -21, 0, 987/8, 0, -3229/16, 0, 11025/256])

    poly_coeff_normal_base_sym = sympy.Matrix([sympy.Rational(x) for x in poly_coeff_normal_base])

if 1:
    n_wilkinson = 6
    
    polynomial_name = f"wilkinson_{n_wilkinson}"

    poly_coeff_normal_base, _ = polygen.wilkinson_polynomial_sympy(n_wilkinson,0)
    
    poly_coeff_normal_base_sym = sympy.Matrix([sympy.Rational(x) for x in poly_coeff_normal_base])

if 0:
    mandelbrot_n = 6
    
    polynomial_name = f"mandelbrot_{mandelbrot_n}"

    poly_coeff_normal_base, _ = polygen.mandelbrot_polynomial_sympy(mandelbrot_n)
    
    poly_coeff_normal_base_sym = sympy.Matrix([sympy.Rational(x) for x in poly_coeff_normal_base])



#%%
filepath_for_solutions = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}"    
filepaths_for_plots_of_solutions  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/plots"
filepaths_for_plots_of_solutions_evolution_iterations = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/plots/solutions_evolution_iterations"
filepaths_for_comrade_matrix  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/comrade_matrix/"
filepaths_for_base_change_time  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/base_change_time.csv"


filename_roots_initial  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/roots_initial.csv"
filename_roots_initial_best  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/roots_initial_best.csv"
filename_condition_number_SpecialPoly  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/condition_numbers.csv"
filename_roots_mlc  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/roots_mlc.csv"
filename_coeffs = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/coeffs.csv"    
filename_coeffs_shift = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/coeffs_shift.csv"    
filename_logs  = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/log.log"
filename_summary_polynomials = f"solutions_files/{polynomial_name}_precisionDigits{precision_digits}_shift_{make_shift_flag}/summary_polynomials.csv"

try:
    os.makedirs("solutions_files")
except FileExistsError:
    None

try:
    os.makedirs(filepath_for_solutions)
except FileExistsError:
    None

try:
    os.makedirs(filepaths_for_plots_of_solutions)
except FileExistsError:
    None

try:
    os.makedirs(filepaths_for_comrade_matrix)
except FileExistsError:
    None


#%%# https://stackoverflow.com/a/2513489
if logging_flag: logging.basicConfig(level=logging.DEBUG, 
                    filename=filename_logs,
                    filemode="a+",
                    format="%(asctime)s,%(msecs)03d %(levelname)-8s [%(filename)s] %(message)s"
                    )

# For running in terminal, use the below one.
#"%(asctime)s,%(msecs)03d %(levelname)-8s [%(filename)s:%(lineno)d] %(message)s"
# For Jupyter Debugging use the below one
# "%(asctime)s,%(msecs)03d %(levelname)-8s [%(filename)s] %(message)s"

# https://stackoverflow.com/a/75618100
# Avoid logging getting filled with matplotlib
if logging_flag: logging.getLogger('matplotlib.font_manager').disabled = True

#%%
if logging_flag: logging.info(f"Using Precision Digits: {precision_digits}")
print(f"Using Precision Digits: {precision_digits}")



#%%
# Make the displacement if you are going to use
# Also obtain the coefficients in Symyp and MPMath
if make_shift_flag:
    if logging_flag: logging.info(f"Doing the shift")
    print(f"Doing the shift")
    start_time = time.time()
    coeff_to_use_to_solve_roots_sym, c_shift = polygen.shift_polynomial_from_coeff_func(poly_coeff_normal_base_sym, 
                                                                           c_displacement)
    end_time = time.time()
    make_shift_time = end_time - start_time
    
    with open(filepath_for_solutions+"/shift_info.txt","+a") as f:
        f.write(f"Time taken for the shift: {make_shift_time} seconds\n")

    coeff_to_use_to_solve_roots_sym = sympy.Matrix([sympy.Rational(x) for x in coeff_to_use_to_solve_roots_sym])

else:
    coeff_to_use_to_solve_roots_sym = poly_coeff_normal_base_sym
    c_shift = 0
    make_shift_time = 0

if logging_flag: logging.info(f"The shift is {c_shift}")
print(f"The shift is c = {c_shift}")

with open(filepath_for_solutions+"/shift_info.txt","+a") as f:
    f.write(f"The shift is c = {c_shift}\n")

#%%
## Obtain the of the polynomials to use in Sympy and MPMath
if logging_flag: logging.info(f"Obtaining the polynomials coefficients in Sympy")
print(f"Obtaining the polynomials coefficients in Sympy")
coeff_to_use_to_solve_roots_mpmath = solvers.sympy_matrix_to_mpmath_matrix(sympy.Matrix(coeff_to_use_to_solve_roots_sym))
coeff_to_use_to_solve_roots_mpmath = [x for x in coeff_to_use_to_solve_roots_mpmath]



#%%
## Obtain the derivative of the polynomials to use in Symyp and MPMath
if logging_flag: logging.info(f"Obtaining the polynomials derivative coefficients in Sympy")
print(f"Obtaining the polynomials derivative coefficients in Sympy")
coeff_derivative_to_use_to_solve_roots_sympy = polygen.derivative_coefficients_from_polynomial_sympy(coeff_to_use_to_solve_roots_sym)

coeff_derivative_to_use_to_solve_roots_mpmath = solvers.sympy_matrix_to_mpmath_matrix(sympy.Matrix(coeff_derivative_to_use_to_solve_roots_sympy))
coeff_derivative_to_use_to_solve_roots_mpmath = [x for x in coeff_derivative_to_use_to_solve_roots_mpmath]



## Root degree
#%%
n_degree = len(coeff_to_use_to_solve_roots_mpmath)-1


#%%
## For saving the results in a file
with open(filename_coeffs, 'w') as file:
    for i in poly_coeff_normal_base_sym:
        file.write(str(i)+'\n')

with open(filename_coeffs_shift, 'w') as file:
    for i in coeff_to_use_to_solve_roots_mpmath:
        file.write(str(i)+'\n')


## This is if the run was started, stopped at anypoint and it need to restart
# This load the existing polynomial already used to calculate the rootd
# We only use the initial column name to see if we have already tried it
if os.path.exists(filename_roots_initial):
    special_poly_already_tried_df = pd.read_csv(filename_roots_initial,
                                             usecols = ["special_polynomial"])

    special_poly_already_tried_list = special_poly_already_tried_df['special_polynomial'].unique().tolist()
else:
    special_poly_already_tried_list = []

#%% # Start the first iteration
iteration_number = 1
MLC_iteration_number = 0



#%% Standard Base
if standard_base_flag:
    if ('Standard_Base' in special_poly_already_tried_list):
        print("The Standard_Base is already done.")
    else:
        special_polynomial_string = "Standard_Base"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
        print(f"Using the {special_polynomial_string}")
        
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.StandardBase_Poly_Class(coeff_to_use_to_solve_roots_sym)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_companion_matrix()
        companion_matrix_sym_evaluation = Special_Poly.companion_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time

        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            companion_matrix_np_evaluation = np.array(companion_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(companion_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                           mode='a',
                                           header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the companion Matrix")
        print(f"Calculating the Companion Matrix")
        companion_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(companion_matrix_sym_evaluation)
        
        # Leave this one as comrade
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(companion_matrix_mp))


        if logging_flag: logging.info(f"Calculating the eigenvalues of the Companion Matrix")
        
        print(f"Calculating the eigenvalues of the Companion Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(companion_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))




#%% ChebyT
if chebyT_flag:
    if ('ChebyT' in special_poly_already_tried_list):
        print("The ChebyT is already done.")
    else:
        special_polynomial_string = "ChebyT"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
        print(f"Using the {special_polynomial_string}")
        
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.ChebyT_Poly_Class(coeff_to_use_to_solve_roots_sym)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time   

        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))


        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
        
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))

#%% Cheby U
if chebyU_flag:
    if ('ChebyU' in special_poly_already_tried_list):
        print("The ChebyU is already done.")
    else:
        special_polynomial_string = "ChebyU"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
        print(f"Using the {special_polynomial_string}")
       
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.ChebyU_Poly_Class(coeff_to_use_to_solve_roots_sym)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time   

        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))


        
        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
        
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                    index = False,
                    mode='a',
                    header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))


#%% Gegenbauer
if gegenbauer_flag :
    if ('Gegenbauer' in special_poly_already_tried_list):
        print("The Gegenbauer is already done.")
    else:
        a = sympy.Rational(2)
        special_polynomial_string = "Gegenbauer"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
        print(f"Using the {special_polynomial_string}")

        start_poly_base_change_time = time.time()
        Special_Poly = pbc.Gegenbauer_Poly_Class(coeff_to_use_to_solve_roots_sym, a)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time_time = end_time - start_poly_base_change_time   

        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                        index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))
        
        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
        
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))

#%% Hermite
if hermite_flag:
    if ('Hermite' in special_poly_already_tried_list):
        print("The Hermite is already done.")
    else:
        special_polynomial_string = "Hermite"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")

        print(f"Using the {special_polynomial_string}")
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.Hermite_Poly_Class(coeff_to_use_to_solve_roots_sym)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time 

        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))


        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
       
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))
#%% Jacobi
if jacobi_flag:
    if ('Jacobi' in special_poly_already_tried_list):
        print("The Jacobi is already done.")
    else:
        a = sympy.Rational(4)
        b = sympy.Rational(6)
        
        special_polynomial_string = "Jacobi"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
        
        print(f"Using the {special_polynomial_string}")
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.Jacobi_Poly_Class(coeff_to_use_to_solve_roots_sym, a, b)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time           

        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))
        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
        
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))
        
#%% Legendre
if legendre_flag:
    if ('Legendre' in special_poly_already_tried_list):
        print("The Legendre is already done.")
    else:
        special_polynomial_string = "Legendre"
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
        
        print(f"Using the {special_polynomial_string}")
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.Legendre_Poly_Class(coeff_to_use_to_solve_roots_sym)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time 
    
        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))

        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
        
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))
        
#%% Laguerre
if laguerre_flag:
    if ('Laguerre' in special_poly_already_tried_list):
        print("The Laguerre is already done.")
    else:
        special_polynomial_string = "Laguerre"
        alpha = sympy.Rational(3)
        if logging_flag: logging.info(f"Using the {special_polynomial_string}")
       
        print(f"Using the {special_polynomial_string}")
        start_poly_base_change_time = time.time()
        Special_Poly = pbc.Laguerre_Poly_Class(coeff_to_use_to_solve_roots_sym, alpha)
        Special_Poly.make_base_changes_matrix_special_poly_sym()
        Special_Poly.make_comrade_matrix()
        comrade_matrix_sym_evaluation = Special_Poly.comrade_matrix_sym.evalf(precision_digits)
        end_poly_base_change_time = time.time()
        poly_base_change_time = end_poly_base_change_time - start_poly_base_change_time 
 
        
        # To obtain the approx condition number of the matrix
        if conditionNumber_flag:
            comrade_matrix_np_evaluation = np.array(comrade_matrix_sym_evaluation).astype(np.float64)
            condition_number_frobenius = np.linalg.cond(comrade_matrix_np_evaluation,p='fro')

            temp_conditionNumber_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string], 
                                                    "condition_number":[condition_number_frobenius],
                                                    "condition_number_p_norm": conditionNumber_p_norm})
            temp_conditionNumber_df.to_csv(filename_condition_number_SpecialPoly,
                                           index = False,
                                            mode='a',
                                            header=not os.path.exists(filename_roots_initial))


        if logging_flag: logging.info(f"Calculating the Comrade Matrix")
        print(f"Calculating the Comrade Matrix")
        comrade_matrix_mp = solvers.sympy_matrix_to_mpmath_matrix(comrade_matrix_sym_evaluation)
        
        with open(filepaths_for_comrade_matrix+f"{special_polynomial_string}.txt","+w") as f:
            f.write(str(comrade_matrix_mp))
        
        if logging_flag: logging.info(f"Calculating the eigenvalues of the Comrade Matrix")
        
        print(f"Calculating the eigenvalues of the Comrade Matrix")
        start_time = time.time()
        solutions, _ = mp.eig(comrade_matrix_mp)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Get all the statistics from the solutions
        if logging_flag: logging.info(f"Storing the results in a DataFrame")
        print(f"Storing the results in a DataFrame")
        temp_statistics_df = solvers.get_statistics_of_solutions_special_poly_in_df(special_polynomial_string,
                                    iteration_number,
                                    execution_time,
                                    solutions,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    c_shift,
                                    n_degree,
                                    precision_digits)
        
        # https://stackoverflow.com/a/17975690
        temp_statistics_df.to_csv(filename_roots_initial,
                                  index = False,
                                  mode='a',
                                  header=not os.path.exists(filename_roots_initial))
        
        temp_base_change_df = pd.DataFrame({"Special_Polynomial":[special_polynomial_string],
                                             "poly_base_change_time":[poly_base_change_time]})

        temp_base_change_df.to_csv(filepaths_for_base_change_time,
                                   index = False,
                                   mode='a',
                                   header=not os.path.exists(filepaths_for_base_change_time))

#%% Read the saved results
solutions_special_polynomial_df = pd.read_csv(filename_roots_initial)

solutions_special_polynomial_df['root'] = solutions_special_polynomial_df['root'].apply(lambda x: mpmathify(x))


#%%
special_polynomials_used_list =  solutions_special_polynomial_df['special_polynomial'].unique().tolist()
# array(['Standard_Base', 'ChebyT', 'ChebyU', 'Gegenbauer', 'Hermite',
#       'Jacobi', 'Legendre', 'Laguerre'], dtype=object)

for special_poly_to_plot in special_polynomials_used_list:
    #special_poly_to_plot = 'Standard_Base'
    index_flag_for_plot_solutions = (solutions_special_polynomial_df['special_polynomial'] ==special_poly_to_plot) & \
                                    (solutions_special_polynomial_df['iteration_number'] ==1)

    solutions_to_plot_newton_disks_df = solutions_special_polynomial_df[index_flag_for_plot_solutions].copy()
    #display(solutions_to_plot_newton_disks_df)

    title_for_plot = f"Newton Discs - {special_poly_to_plot}"
    figsize = (10, 5)
    filepaths_for_plots_of_solutions_polynomial = filepaths_for_plots_of_solutions + "/" +special_poly_to_plot 
    solvers.plot_newton_circles_from_df(solutions_to_plot_newton_disks_df,
                                        filepaths_for_plots_of_solutions_polynomial,
                                        title_for_plot,
                                        figsize)


#%% Get converged Roots by method
summary_polynomials_df = duckdb.sql(
"""
--sql
SELECT
    *
FROM
    solutions_special_polynomial_df
WHERE
    1=1
   --AND newton_condition_flag = 1 
;
"""     
).df()

display(summary_polynomials_df)


#%% Get Group by of isolated solutions by method in the first iteration

summary_polynomials_df = duckdb.sql(
"""
--sql
SELECT
    special_polynomial
    , SUM(isolated_disk_flag)::INTEGER AS counting_disks_isolated
    , SUM(CASE WHEN newton_condition_flag = 1 THEN 1 ELSE 0 END)::INTEGER AS counting_converged_roots
    , SUM(CASE WHEN newton_condition_flag = 0 THEN 1 ELSE 0 END)::INTEGER AS counting_not_converged_roots
FROM
    solutions_special_polynomial_df
WHERE
   iteration_number	= 1 
GROUP BY
    special_polynomial
ORDER BY
    counting_converged_roots DESC
;
"""     
).df()

display(summary_polynomials_df)


summary_polynomials_df.to_csv(filename_summary_polynomials, index = False)

# Check the max of counting_converged_roots
# If it is 0, then something is wrong, probably add more digits


numberMaxConvergedSolutions = summary_polynomials_df['counting_converged_roots'].max()
# The 0.5 is just a way to check if it is 0.
if numberMaxConvergedSolutions < 0.5:
    print("The methods didn't find any converged solutions")
    print("Please increase the number of digits")
    sys.exit()


#%%
# Using Plotly
#if 0:
#    # https://plotly.com/python/line-and-scatter/
#    solutions_special_polynomial_roots_plotly = px.scatter(solutions_special_polynomial_df,                                         
#                                                    x = 'root_real_part',
#                                                    y = 'root_imag_part', 
#                                                    color="special_polynomial", 
#                                                    symbol="special_polynomial",
#                                                    width=900, height=700)
#
#
#    solutions_special_polynomial_roots_plotly.show()

#https://plotly.com/python/bubble-charts/
#solutions_special_polynomial_circles_plotly = px.scatter(solutions_special_polynomial_df,
#                                                 x="root_real_part", 
#                                                 y="root_imag_part",
#                                                 size="radius_newton_disk", 
#                                                 color="special_polynomial",
#                                                 symbol="special_polynomial")
##solutions_special_polynomial_plotly.show()
#
#
#fig = go.Figure(data = solutions_special_polynomial_roots_plotly.data + solutions_special_polynomial_circles_plotly.data)
#fig.show()


#%%
## Get the method with the most converged roots

converged_roots_method_df = duckdb.sql(
"""
--sql
WITH CONVERGED_ROOTS_CTE AS (
SELECT
    special_polynomial
    , SUM(isolated_disk_flag)::INTEGER AS counting_disks_isolated
    , SUM(newton_condition_flag)::INTEGER AS counting_converged_roots
    , ROW_NUMBER() OVER(ORDER BY counting_converged_roots DESC) as row_numb_cond
FROM
    solutions_special_polynomial_df
WHERE
   iteration_number	= 1 
GROUP BY
    special_polynomial
ORDER BY
    counting_converged_roots DESC
)
SELECT
    special_polynomial
    , counting_converged_roots
FROM
    CONVERGED_ROOTS_CTE
WHERE
    1=1
    AND row_numb_cond = 1
;
"""     
).df()

#%% Filter the converged solutions from the DataFrame
best_polynomial_method_string = converged_roots_method_df['special_polynomial'].values[0]

index_best_polynomial = solutions_special_polynomial_df['special_polynomial'] == best_polynomial_method_string

index_total_filter = index_best_polynomial #& index_first_iteration & index_no_MLC_iteration


#%%
solutions_special_polynomial_most_newton_condition_df = solutions_special_polynomial_df[index_total_filter].copy()

solutions_special_polynomial_most_newton_condition_df.to_csv(filename_roots_initial_best, index = False)



#%%
###################################

# SECOND PART

###################################

#%%
## Now let's do the second part of iterating with the MLC being reduced.
solutions_nonConv_and_Conv = solutions_special_polynomial_most_newton_condition_df['root'].values.tolist()


#%%
## Make the Newton Circles
if logging_flag: logging.info(f"Make the Newton Circles")
print(f"Make the Newton Circles")
solutions_List = solvers.newton_disks_generator_from_only_solutions_first(solutions_nonConv_and_Conv, 
                                                coeff_to_use_to_solve_roots_mpmath, 
                                                coeff_derivative_to_use_to_solve_roots_mpmath,
                                                n_degree, 
                                                precision_digits)  


#%%
## Generate the Newton Condition Flag
if logging_flag: logging.info(f"Generating first Newton Condition Flags")
print(f"Generating first Newton Condition Flags")
solutions_List = solvers.solutions_generate_newton_condition(solutions_List,
                                    n_degree)

#%%
count_Converged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 1])
count_nonConverged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 0])

if logging_flag: logging.info(f"Number Converged Solutions:     {count_Converged_Solutions}")
print(f"Number Converged Solutions:     {count_Converged_Solutions}")
if logging_flag: logging.info(f"Number Non Converged Solutions: {count_nonConverged_Solutions}")
print(f"Number Non Converged Solutions: {count_nonConverged_Solutions}")


#%% 
## Apply Newton Raphson on converged Solutions and change the value
## This edits the solutions_List list so it gets updated

if logging_flag: logging.info(f"Doing First Newton Raphson on converged solutions")
print(f"Doing First Newton Raphson on converged solutions")
iteration_count_nr_max = 30
solutions_List = solvers.solutions_apply_newton_raphson(solutions_List,
                                                coeff_to_use_to_solve_roots_mpmath,
                                                coeff_derivative_to_use_to_solve_roots_mpmath,
                                                n_degree,
                                                iteration_count_nr_max,
                                                newton_raphson_tolerance,
                                                precision_digits)


#%%
## Let's position the super converged at the end of the list
#https://stackoverflow.com/questions/403421/how-do-i-sort-a-list-of-objects-based-on-an-attribute-of-the-objects
solutions_List = sorted(solutions_List, key=lambda x: x.super_converged)

#%%
## For Testing
solutions_List_values_string = [str(x.solution) for x in solutions_List]
solutions_List_values_string_for_file = '\n'.join(solutions_List_values_string)


#%%
count_Converged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 1])
count_nonConverged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 0])

if logging_flag: logging.info(f"Number Converged Solutions:     {count_Converged_Solutions}")
print(f"Number Converged Solutions:     {count_Converged_Solutions}")
if logging_flag: logging.info(f"Number Non Converged Solutions: {count_nonConverged_Solutions}")
print(f"Number Non Converged Solutions: {count_nonConverged_Solutions}")


count_nonConverged_Solutions_before_MLC_iteration = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 0])



#%%
# If all solutions didn't converge in the first try
# Do the MLC
# Do this iteraration to get a better aproximation of the non converged solutions
# This is the second iteration with a new set of solutions converged.

k_iterations_Lagrange_for_precision_update_limit = 3

#%%
iteration_number = 2
iter_MLC = 1
iter_MLC_before_stop_iteration_limit = 7
tol_mlc = mpf('1e-15')
eps = mpf('2.2e-16')
maxiter_MLC = 20 # EV Code

#%%
while count_nonConverged_Solutions_before_MLC_iteration > 0 and iter_MLC <= iter_MLC_before_stop_iteration_limit:
    # This is to iterate while the MLC converges
    # Also, this should update the precision digits if it hasn't converged
    # any more roots in a while

    ## Separate Converged from Non Converged for the MLC iteration
    solutions_Converged_list = [sol.solution for sol in solutions_List if sol.newton_condition_flag == 1].copy()
    solutions_nonConverged_list = [sol.solution for sol in solutions_List if sol.newton_condition_flag == 0].copy()

    # To know if there should be an improvement after the MLC iteration
    count_nonConverged_Solutions_before_MLC_iteration = len(solutions_nonConverged_list)
    if count_nonConverged_Solutions_before_MLC_iteration == 0:
        # Verify here just in case
        # This is going to break in the for and go to false in the while and finish the iterations
        if logging_flag: logging.info("Already have all the solutions converged")
        print("Already have all the solutions converged")
        break

    solutions_nonConv_and_Conv = solutions_nonConverged_list + solutions_Converged_list

    #print(f"Iteration {iter_MLC} of the MLC")
    if logging_flag: logging.info(f"Iteration_number of converged solutions: {iteration_number}")
    if logging_flag: logging.info(f"Iteration MLC: {iter_MLC}")
    print(f"Iteration_number of converged solutions: {iteration_number}")
    print(f"Iteration MLC: {iter_MLC}")

    if logging_flag: logging.info(f"Making the MLC Matrix of {count_nonConverged_Solutions_before_MLC_iteration}x{count_nonConverged_Solutions_before_MLC_iteration}")
    print(f"Making the MLC Matrix of {count_nonConverged_Solutions_before_MLC_iteration}x{count_nonConverged_Solutions_before_MLC_iteration}")


    start_time = time.time()

    ModLagrangeCoeff = solvers.MLC(coeff_to_use_to_solve_roots_mpmath,
                                    solutions_nonConv_and_Conv,
                                    solutions_nonConverged_list,
                                    precision_digits)
    

    if cps_or_ev_string == 'CPS':
        CPS = mp.diag(solutions_nonConverged_list) - ModLagrangeCoeff
        if logging_flag: logging.info(f"Calculating the Eigenvalues of the MLC")
        print(f"Calculating the Eigenvalues of the MLC")
        solutions_nonConverged_list = mpmath.eig(CPS)[0]


    if cps_or_ev_string == 'EV':
        # Doing the EV method
        ModLagrangeCoeff_Row = ModLagrangeCoeff[0,:].copy()
        if logging_flag: logging.info(f"Doing the EV method for getting the non converged solutions")
        print(f"Doing the EV method for getting the non converged solutions")
        try:
            solutions_nonConverged_list = solvers.EV(S_original = solutions_nonConverged_list,
                                                    L_original = ModLagrangeCoeff_Row,
                                                    tol = tol_mlc,
                                                    maxiter = maxiter_MLC,
                                                    eps = eps)
        except ZeroDivisionError:
            print("Error with ZeroDivisionError")
            precision_digits = int(1.2*precision_digits)
            if logging_flag: logging.info("Increasing the precision digits")
            print("Increasing the precision digits")
            mp.dps = precision_digits

    end_time = time.time()
    execution_time = end_time - start_time
    solutions_to_write = solutions_nonConverged_list + solutions_Converged_list


    print("\n")

    # With the udpated ones, grab a possible converged solutions
    # Update the solutions list and test if something cnew converged
    # Remember that the non converged solutions are before in the list order
    # So it is okay to update using the range of the first entries
    for i in range(len(solutions_nonConverged_list)):
        solutions_List[i].solution = solutions_nonConverged_list[i]


    ## Before the update of the Newton Radius
    if logging_flag: logging.info("Before the update of the Newton Radius")
    print("Before the update of the Newton Radius")

    count_Converged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 1])
    count_nonConverged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 0])

    if logging_flag: logging.info(f"Number Converged Solutions:     {count_Converged_Solutions}")
    print(f"Number Converged Solutions:     {count_Converged_Solutions}")
    if logging_flag: logging.info(f"Number Non Converged Solutions: {count_nonConverged_Solutions}")
    print(f"Number Non Converged Solutions: {count_nonConverged_Solutions}")

    print("")

    ## Update the new solutions Newton Radius to check for possible new converge
    if logging_flag: logging.info("Update the new solutions Newton Radius to check for possible new converge")
    print("Update the new solutions Newton Radius to check for possible new converge")
    solutions_List = solvers.solutions_update_newton_radius(solutions_List,
                                    coeff_to_use_to_solve_roots_mpmath,
                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                    n_degree,
                                    precision_digits)


    ## Generate the Newton Condition Flag after the new Newton Radius if any
    if logging_flag: logging.info("Generate the Newton Condition Flag after the new Newton Radius if any")
    print("Generate the Newton Condition Flag after the new Newton Radius if any")
    solutions_List = solvers.solutions_generate_newton_condition(solutions_List,
                                        n_degree)


    # Apply Newton Raphson on converged Solutions and change the value
    # This edits the solutions_List list so it gets updated
    # Update before getting the new Newton Radius/Condition
    # Better precision in the already converged solution
    # Potentially increases the finding of new solutions
    
    print("")

    if logging_flag: logging.info("Apply Newton Raphson on new converged Solutions and change the value, if any")
    print("Apply Newton Raphson on new converged Solutions and change the value, if any")

    print("")
    
    iteration_count_nr_max = 30
    
    solutions_List = solvers.solutions_apply_newton_raphson(solutions_List,
                                                    coeff_to_use_to_solve_roots_mpmath,
                                                    coeff_derivative_to_use_to_solve_roots_mpmath,
                                                    n_degree,
                                                    iteration_count_nr_max,
                                                    newton_raphson_tolerance,
                                                    precision_digits)


    # After the update of the Newton Radius

    if logging_flag: logging.info("After the update of the Newton Radius in MLC iteration")
    print("After the update of the Newton Radius in MLC iteration")

    count_Converged_Solutions = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 1])
    count_nonConverged_Solutions_after_MLC_iteration = len([sol.newton_condition_flag for sol in solutions_List if sol.newton_condition_flag == 0])

    if logging_flag: logging.info(f"Number Converged Solutions in MLC: iteration:    {count_Converged_Solutions}")
    print(f"Number Converged Solutions in MLC: iteration:    {count_Converged_Solutions}")
    if logging_flag: logging.info(f"Number Non Converged Solutions in MLC iteration: {count_nonConverged_Solutions_after_MLC_iteration}")
    print(f"Number Non Converged Solutions in MLC iteration: {count_nonConverged_Solutions_after_MLC_iteration}")


    ## Save to file with the roots iterations.
    root_nth_stringlist = [f"root_{i}" for i in range(n_degree)]
    root_nth_number = [i for i in range(n_degree)]

    solution_for_special_polynomial_list = [x.solution for x in solutions_List]

    solution_for_special_polynomial_real_part_list = [np.float64(x.solution.real) for x in solutions_List]
    solution_for_special_polynomial_imag_part_list = [np.float64(x.solution.imag) for x in solutions_List]

    newton_radius_list = [x.newton_radius for x in solutions_List]
    newton_condition_number_list = [np.float64(x.newton_condition_number) for x in solutions_List]
    newton_condition_flag_list = [np.float64(x.newton_condition_flag) for x in solutions_List]

    temp_df = pd.DataFrame({"special_polynomial":"MLC_Iteration_method",
                            "iteration_number":iteration_number,
                            "MLC_iteration":iter_MLC,
                            "root_nth":root_nth_stringlist,
                            "root_nth_number":root_nth_number,
                            "time":execution_time,
                            "c_shift":c_shift,
                            "root":solution_for_special_polynomial_list,
                            "root_real_part":solution_for_special_polynomial_real_part_list,
                            "root_imag_part":solution_for_special_polynomial_imag_part_list,
                            "radius_newton_disk":newton_radius_list,
                            "isolated_disk_flag":-1, # This is defined later
                            "newton_condition":newton_condition_number_list,
                            "newton_condition_flag":newton_condition_flag_list,
                            "precision_digits":precision_digits,
                            "cps_or_ev_string":cps_or_ev_string
                            })


    # For Isolated Newton Disks 
    newton_disks_list_updated = [solvers.CircleObject(sol, rad) for sol,rad in zip(solution_for_special_polynomial_list ,newton_radius_list)]

    circle_tagging_isolated_list, circle_tagging_insersection_list, _ , _  = solvers.CircleIntersection(solution_for_special_polynomial_list,
                                                                                                        newton_disks_list_updated)
   

    temp_df['isolated_disk_flag'] =  temp_df['root_nth_number'].apply(lambda x: 1 if x in circle_tagging_isolated_list else 0)


    # https://stackoverflow.com/a/17975690
    # Save with header
    temp_df.to_csv(filename_roots_mlc,
                   index = False,
                   mode='a',
                   header=not os.path.exists(filename_roots_mlc))


    if count_nonConverged_Solutions_after_MLC_iteration < count_nonConverged_Solutions_before_MLC_iteration:
        if logging_flag: logging.info("New solutions converged")
        print("New solutions converged")
        print("\n-----------------------------------------------\n")
        ## Let's position the super converged at the end of the list
        #https://stackoverflow.com/questions/403421/how-do-i-sort-a-list-of-objects-based-on-an-attribute-of-the-objects
        solutions_List = sorted(solutions_List, key=lambda x: (x.super_converged, fabs(x.solution) ))
        iteration_number += 1
        iter_MLC = 1



    else:
        if logging_flag: logging.info("Keep the MLC iteration. No new Converged Solutions")
        print("Keep the MLC iteration. No new Converged Solutions")
        print("\n-----------------------------------------------\n")
        iter_MLC += 1
        if iter_MLC > k_iterations_Lagrange_for_precision_update_limit:
            precision_digits = int(1.2*precision_digits)
            if logging_flag: logging.info("Increasing the precision digits")
            print(f"Increasing the precision digits, using precision_digits = {precision_digits}")
            mp.dps = precision_digits


   


#%%
if logging_flag: logging.info("Saving the final results of the algorithm.")
print("Saving the final results of the algorithm.")

final_solutions_path = filepath_for_solutions + "/final_roots.txt"

with open(final_solutions_path,'+w') as f:
    for line in solutions_List:
        f.write(str(line.solution)+'\n')

## Evaluate the obtained solutiones in the polynomial.
solutions_evaluated =  [solvers.horner_mpmath(coeff_to_use_to_solve_roots_mpmath,
                                              x.solution,
                                              precision_digits) for x in solutions_List]

solutions_magnitude_evaluated = [abs(x) for x in solutions_evaluated]


#Plot the evolution of the results through the iteration (if any)

#%%
first_solutions_special_polynomial_df = pd.read_csv(filename_roots_initial_best)



#%%
mlc_iterations_with_solutions_path_flag = os.path.exists(filename_roots_mlc)
if mlc_iterations_with_solutions_path_flag:
    mlc_iterations_with_solutions_df = pd.read_csv(filename_roots_mlc)

    total_iteration_evolution_solutions_df =  pd.concat([first_solutions_special_polynomial_df,
                                                        mlc_iterations_with_solutions_df])
else:
    total_iteration_evolution_solutions_df = first_solutions_special_polynomial_df
#%%
# To get the distinct iterations combination
iteration_combination_df = duckdb.sql(
"""
SELECT
    DISTINCT
    iteration_number
    , MLC_iteration
FROM
    total_iteration_evolution_solutions_df
ORDER BY
    iteration_number, MLC_iteration
"""
).df()

# %%
iteration_number_combination_list = iteration_combination_df['iteration_number'].values.tolist()
MLC_iteration_combination_list = iteration_combination_df['MLC_iteration'].values.tolist()

# %%
for (iter_num, mlc_num) in zip(iteration_number_combination_list, MLC_iteration_combination_list):
    index_iter_num_flag_for_plot_solutions = (total_iteration_evolution_solutions_df['iteration_number'] == iter_num)
    index_mlc_num_flag_for_plot_solutions = (total_iteration_evolution_solutions_df['MLC_iteration'] == mlc_num)

    index_total_combination_flag = (index_iter_num_flag_for_plot_solutions & index_mlc_num_flag_for_plot_solutions)

    solutions_to_plot_newton_disks_df = total_iteration_evolution_solutions_df[index_total_combination_flag].copy()

    print(f"Making The plot: Newton Discs - Iter Number: {iter_num} - MLC Num: {mlc_num}")
    title_for_plot = f"Newton Discs - Iter Number: {iter_num} - MLC Num: {mlc_num}"
    
    figsize = (10, 5)
    filepaths_for_plots_of_solutions_polynomial = filepaths_for_plots_of_solutions + "/" + f"Iteration_with_MLC__iternum_{iter_num}__mlc_num_{mlc_num}" 
    solvers.plot_newton_circles_from_df(solutions_to_plot_newton_disks_df,
                                        filepaths_for_plots_of_solutions_polynomial,
                                        title_for_plot,
                                        figsize)


#%%
total_iteration_evolution_solutions_df['iteration_total'] = (
    'iter_' + total_iteration_evolution_solutions_df['iteration_number'].apply(str) + '_'
    + 'MLC_' + total_iteration_evolution_solutions_df['MLC_iteration'].apply(str)

)



#%%

# This part is to make the evolution of all the iterations

ax = sns.scatterplot(data = total_iteration_evolution_solutions_df,
              x = 'root_real_part',
              y = 'root_imag_part',
              hue = 'iteration_total')


plt.xlim(total_iteration_evolution_solutions_df['root_real_part'].min() -1,
          total_iteration_evolution_solutions_df['root_real_part'].max() + 1)   # X-axis from -5 to 5
plt.ylim(total_iteration_evolution_solutions_df['root_imag_part'].min() - 1,
          total_iteration_evolution_solutions_df['root_imag_part'].max() + 1)

#plt.axis('equal')
plt.grid()
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=1)

plt.xlabel("Real Part")
plt.ylabel("Imaginary Part")



plt.savefig(filepaths_for_plots_of_solutions_evolution_iterations+".png")
plt.savefig(filepaths_for_plots_of_solutions_evolution_iterations+".svg")

plt.plot()
# %%
# Do the same plot with plotly

import plotly.express as px
#df = px.data.iris()
fig = px.scatter(total_iteration_evolution_solutions_df, 
                 x = "root_real_part",
                 y = "root_imag_part",
                 color="iteration_total")
fig.show()


# %%
df = pd.DataFrame({'x': [1, 2, 3], 'y': [4, 5, 6], 'size': [10, 20, 30]})

# Create a scatter plot where each point is a circle
#import plotly.graph_objects as go
#import pandas as pd
#
#df = pd.DataFrame({'x': [1, 3, 5], 'y': [2, 4, 1], 'radius': [0.5, 0.8, 0.3]})
#
#fig = go.Figure()
## Add circles as shapes
#shapes = []
#for index, row in df.iterrows():
#    shapes.append(dict(
#        type="circle",
#        xref="x", yref="y",
#        x0=row['x'] - row['radius'], y0=row['y'] - row['radius'],
#        x1=row['x'] + row['radius'], y1=row['y'] + row['radius'],
#        line_color="Blue",
#        fillcolor="LightSkyBlue",
#        opacity=0.5
#    ))
#
#fig.update_layout(shapes=shapes)
#fig.show()
# %%
# Plot the circles for an specific iteration_combination_df
iter_number_value_to_plot = 12
MLC_iteration_value_to_plot = 1

iter_number_df_keys = (total_iteration_evolution_solutions_df['iteration_number'] == iter_number_value_to_plot)
MLC_iteration_number_df_keys = (total_iteration_evolution_solutions_df['MLC_iteration'] == MLC_iteration_value_to_plot)

keys_to_plot = (iter_number_df_keys & MLC_iteration_number_df_keys)
#%%
just_one_iteration_df = total_iteration_evolution_solutions_df[keys_to_plot].copy()
# %%
fig = go.Figure()

fig = px.scatter(total_iteration_evolution_solutions_df, 
                 x = "root_real_part",
                 y = "root_imag_part",
                 color="iteration_total")

## Add circles as shapes
shapes = []
for index, row in just_one_iteration_df.iterrows():
    shapes.append(dict(
        type="circle",
        xref="x", yref="y",
        x0=row['root_real_part'] - row['radius_newton_disk'], y0=row['root_imag_part'] - row['radius_newton_disk'],
        x1=row['root_real_part'] + row['radius_newton_disk'], y1=row['root_imag_part'] + row['radius_newton_disk'],
        line_color="Blue",
        fillcolor="LightSkyBlue",
        opacity=0.5
    ))

fig.update_layout(shapes=shapes)
# %%
with pd.option_context('display.max_rows', None):
    display(just_one_iteration_df[['root_real_part',
                                'root_imag_part',
                                'radius_newton_disk']])
# %%
