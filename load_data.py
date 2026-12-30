# Loading events logs from XES or CSV file and declarative constraints from JSON file

import json
import os
import pandas as pd
#----------------------------------------
def convert_xes_to_csv(xes_path, csv_path):
    # pm4py is only imported here because it is slow to load and not needed for CSV files
    import pm4py

    df = pm4py.convert_to_dataframe(pm4py.read_xes(xes_path))
    if df.empty:
        raise ValueError("The events logs dataframe is empty. Please check the input file.")
    # Sort by case identifier and by event timestamp within each case
    df = df.sort_values(by=["case:concept:name", "time:timestamp"], ascending=[True, True])
    df.to_csv(csv_path, index=False)
#----------------------------------------
def load_events_logs(file_path):
    """Load event logs from a .csv or .xes file.

    An XES file is converted once to a CSV file with the same name next to it. To save processing
    time, this CSV file is reused as long as it is not older than the XES file.
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Event log not found: {file_path}")

    base, extension = os.path.splitext(file_path)
    if extension.lower() == ".csv":
        return pd.read_csv(file_path)
    if extension.lower() != ".xes":
        raise ValueError(f"Unsupported event log format: {extension}. Please provide a .xes or .csv file.")

    csv_path = base + ".csv"
    if not os.path.isfile(csv_path) or os.path.getmtime(csv_path) < os.path.getmtime(file_path):
        convert_xes_to_csv(file_path, csv_path)
    return pd.read_csv(csv_path)
#-------------------------------------------
def load_declarative_constraints(file_path):

    # Return the constraints (list of dicts), the irrelevant and discrete numeric columns, and the
    # optional attribute_selection and decision_tree settings
    with open(file_path, 'r') as file:
        data = json.load(file)
    # Optional rule to select the attributes for the reduced activation conditions (see check_conformance.py)
    # and optional stopping rule of the decision trees (see build_decision_trees.py)
    return (data["constraints"], data.get("irrelevant_columns", []), data.get("discrete_numeric_columns", []),
            data.get("attribute_selection"), data.get("decision_tree"))
#-------------------------------------------
def load_data_function(events_logs_path, declarative_constraints_path):
   
    event_logs = load_events_logs(events_logs_path)
    declarative_constraints, irrelevant_columns, discrete_numeric_columns, attribute_selection, decision_tree = load_declarative_constraints(declarative_constraints_path)

    return event_logs, declarative_constraints, irrelevant_columns, discrete_numeric_columns, attribute_selection, decision_tree
#--------------------------------------------
