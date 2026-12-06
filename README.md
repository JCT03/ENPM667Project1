# Results

The simulated results can be ran with
```
python AFST-SMC.py
```
The results will be output to the terminal and all plots will be saved to the project directory in a labelled sub-directory. The parameters can be modified at the top of the AFST-SMC.py file.

# Parameter Searches
The parameter search for the sliding mode controller can be ran with:
```
python param_search/smc.py
```

The parameter search for the super-twisting sliding mode controller can be ran with:
```
python param_search/stsmc.py
```

The parameter search for the adaptive fuzzy sliding mode controller can be ran with:
```
python param_search/afsmc.py
```

The parameter search for the adaptive fuzzy super-twisting sliding mode controller can be ran with:
```
python param_search/afstsmc.py
```

For each parameter search, the results will be printed to the terminal.

# Dependencies
Dependencies are listed in requirements.txt