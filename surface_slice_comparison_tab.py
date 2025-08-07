from dash import html, dcc, callback, Output, Input
import plotly.express as px
import pandas as pd
from simulation_database import simulations_database

# from CharLESForces import *
import plotly.graph_objects as go
import numpy as np
import scipy.signal
import scipy.io
from dash import State
import dash
from dash_extensions.javascript import assign as JsCode  # ✅ Correct import
from short_scripts.autocorrelation import *
import os


def cart2pol(x, y):
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return (rho, phi)


class NektarCSVSlice:
    def __init__(
        self,
        U_ref=1,
        L_ref=0.25,
        rho_ref=1.2,
        area_ref=0.25 * 0.7,
        legend_label="Nektar++ Simulation",
    ):
        self.U_ref = U_ref
        self.L_ref = L_ref
        self.rho_ref = rho_ref
        self.area_ref = area_ref
        self.CTU = L_ref / U_ref
        self.variables = []
        # self.timestamps = []
        # self.filename_readme = None
        self.legend_label = legend_label
        self.type = "Nektar++"

    def import_csv_data(self, filename):

        self.Data = pd.read_csv(filename)

        if "Cp" in self.Data.keys():
            self.Data.rename(columns={"Cp": "Avg Cp"}, inplace=True)
        if "Cf_mag" in self.Data.keys():
            self.Data.rename(columns={"Cf_mag": "Avg Cf"}, inplace=True)
        if "Cfx" in self.Data.keys():
            self.Data.rename(columns={"Cfx": "Avg Cfx"}, inplace=True)
        if "# x" in self.Data.keys():
            self.Data.rename(columns={"# x": "x"}, inplace=True)


class CharLESProbes:

    def __init__(
        self,
        U_ref=12.5,
        L_ref=0.25,
        rho_ref=1.2,
        area_ref=0.25 * 0.7,
        legend_label="CharLES Simulation",
    ):
        self.U_ref = U_ref
        self.L_ref = L_ref
        self.rho_ref = rho_ref
        self.area_ref = area_ref
        self.CTU = L_ref / U_ref
        self.variables = []
        self.timestamps = []
        self.filename_readme = None
        self.legend_label = legend_label
        self.type = "CharLES"

    def import_probes_README(self, filename_readme):

        f = open(filename_readme, "r")
        line = 0
        list_data = []
        for x in f:
            strings = x.split(" ")
            stringss = [txt for txt in strings if txt]
            if (
                stringss[0] == "0"
            ):  # when probes are appended it only keeps the last set
                list_data = []
            if line > 1:
                data = stringss
                list_data.append(data)
            if line == 0:
                VARS = x.split("VARS")[-1]
                VARS_list = VARS.split(" ")
                while "" in VARS_list:
                    VARS_list.remove("")
                VARS_list[-1] = VARS_list[-1][:-1]
                print("Importable VARS :", VARS_list)
                self.all_importable_variables = VARS_list
            line = line + 1

        Data = np.zeros((len(list_data), len(list_data[0])))
        rows_to_remove = 0
        for i in range(len(list_data)):
            try:
                Data[i, :] = np.array(list_data[i])
            except:
                Data = Data[:-1]
        self.Data = pd.DataFrame(Data, columns=["Probe", "x", "y", "z"])
        self.nb_probes = len(self.Data["x"])
        f.close()
        self.filename_readme = filename_readme

    def read_variables(self, filename, variable):
        self.variables.append(variable.lower())
        timestamps = []

        f = open(filename, "r")
        for x in f:
            if "#PROBE NAME" in x:
                pass
            elif "# " in x:
                pass
            else:
                strings = x.split(" ")
                time_step = int(strings[0])
                time = float(strings[1])
                nb_probes = strings[2]
                self.nb_probes = nb_probes
                timestamps.append(time)

                values = np.array(strings[3:], dtype="float")
                self.Data["t=" + str(time) + ":" + variable.lower()] = values
        self.timestamps = timestamps

        f.close()

    def read_all_available_variables(self):

        if self.filename_readme == None:
            print("ERROR: .README not yet imported")
        else:
            path = os.path.split(self.filename_readme)[0]
            print(path)
            readme_filename = os.path.split(self.filename_readme)[1]
            print("README :", readme_filename)
            filename_prefix = readme_filename[:-7]  # remove .README

            files = [
                i
                for i in os.listdir(path)
                if os.path.isfile(os.path.join(path, i)) and filename_prefix in i
            ]
            files.remove(readme_filename)
            print("Files to import:", files)
            NbFiles = len(files)
            for i in range(NbFiles):
                file = path + "/" + files[i]
                myfile = open(file, "r")
                myline = myfile.readline()
                myline = myfile.readline()
                VARIABLE = myline.split("VAR")[-1]
                VARIABLE = VARIABLE.replace("*:", "")
                VARIABLE = VARIABLE.replace("\n", "")
                VARIABLE = VARIABLE.replace(" ", "")
                print("VAR = ", VARIABLE, "from file =", files[i])
                myfile.close()

                self.read_variables(file, VARIABLE)
            N = len(self.Data.columns.values)
            print(
                self.Data.columns.values[0 : min(8, N)], "... are the dataframe headers"
            )
            print("Finished importing all variables")

            timestamp_idx = -1
            time = self.timestamps[timestamp_idx]
            variable = "proj(avg(p))"
            data = self.Data["t=" + str(time) + ":" + variable]
            self.Data["t=" + str(time) + ":" + "Avg Cp"] = data / (
                0.5 * self.rho_ref * self.U_ref * self.U_ref
            )
            self.Data["Avg Cp"] = data / (0.5 * self.rho_ref * self.U_ref * self.U_ref)

            variable = "avg(tau_wall())"
            data = self.Data["t=" + str(time) + ":" + variable]
            self.Data["t=" + str(time) + ":" + "Avg Cf"] = data / (
                0.5 * self.rho_ref * self.U_ref * self.U_ref
            )
            self.Data["Avg Cf"] = data / (0.5 * self.rho_ref * self.U_ref * self.U_ref)

            variable = "avg(tau_wall(0))"
            data = self.Data["t=" + str(time) + ":" + variable]
            self.Data["t=" + str(time) + ":" + "Avg Cfx"] = data / (
                0.5 * self.rho_ref * self.U_ref * self.U_ref
            )
            self.Data["Avg Cfx"] = data / (0.5 * self.rho_ref * self.U_ref * self.U_ref)


layout = html.Div(
    [
        html.H3("Surface Slices Analysis"),
        html.Div(
            [
                # Controls column (30%)
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    "Select Slice:",
                                    style={"marginRight": "10px", "fontWeight": "bold"},
                                ),
                                dcc.Dropdown(
                                    ["Y = -250mm", "Y = -711.8mm"],
                                    "Y = -250mm",
                                    id="dropdown-selection-slice-name",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    style={"width": "100%", "marginBottom": "20px"},
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                dcc.Dropdown(
                                    ["Avg Cp", "Avg Cf", "Avg Cfx"],
                                    "Avg Cp",
                                    id="dropdown-selection-variable",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    style={"width": "100%", "marginBottom": "20px"},
                                )
                            ]
                        ),
                        html.Div(
                            html.Button(
                                "Update Plots",
                                id="update-button",
                                n_clicks=0,
                                style={"padding": "10px 20px"},
                            ),
                            style={"textAlign": "center", "marginTop": "20px"},
                        ),
                    ],
                    style={
                        "width": "30%",
                        "padding": "10px",
                        "boxSizing": "border-box",
                        "border": "1px solid black",
                    },
                ),
                # Graph column (70%)
                html.Div(
                    [dcc.Graph(id="slice-graph1")],
                    style={
                        "width": "100%",
                        "padding": "10px",
                        "boxSizing": "border-box",
                        "border": "1px solid black",
                    },
                ),
            ],
            style={"display": "flex", "flexDirection": "row", "width": "100%"},
        ),
        html.Div(
            [
                # html.Div([dcc.Graph(id='forces-graph4')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'}),
                # html.Div([dcc.Graph(id='forces-graph2')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'}),
                # html.Div([dcc.Graph(id='forces-graph3')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'})
            ],
            style={"display": "flex", "gap": "10px"},
        ),
    ]
)


# Example callback (if needed)
@callback(
    Output("slice-graph1", "figure"),
    Input("update-button", "n_clicks"),  # Only trigger on button click
    State("dropdown-selection-list-simulations", "value"),
    State("dropdown-selection-slice-name", "value"),
    State("dropdown-selection-variable", "value"),
)
def update_forces_graph(n_clicks, list_sim_name, slice_name, variable):
    if n_clicks == 0:
        # Prevent update on initial load
        raise dash.exceptions.PreventUpdate

    filexists = True

    fig1 = go.Figure()
    for i in range(len(list_sim_name)):
        sim_name = list_sim_name[i]
        simulation_path = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["Path"]
        solver = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["Solver"]

        if solver == "CharLES":
            if slice_name == "Y = -250mm":
                readme_filename = simulation_path + "/probes/y250/y250_line.README"
            else:
                readme_filename = simulation_path + "/probes/y711/y711_line.README"

            ynormal_slice = CharLESProbes(
                U_ref=12.5, L_ref=0.25, rho_ref=1.2, area_ref=0.25 * 0.7
            )

            try:
                ynormal_slice.import_probes_README(readme_filename)
                ##importing variable of interest
                ynormal_slice.read_all_available_variables()
            except:
                filexists = False

        elif solver == "Nektar++":
            if slice_name == "Y = -250mm":
                if variable in ["Avg Cp"]:
                    filename = simulation_path + "/surfaces/csv_files/y250_surf_avg.csv"
                elif variable in ["Avg Cf", "Avg Cfx"]:
                    filename = simulation_path + "/surfaces/csv_files/y250_wss_avg.csv"
                else:
                    print("variable unknown")
            else:
                if variable in ["Avg Cp"]:
                    filename = simulation_path + "/surfaces/csv_files/y711_surf_avg.csv"
                elif variable in ["Avg Cf", "Avg Cfx"]:
                    filename = simulation_path + "/surfaces/csv_files/y711_wss_avg.csv"
                else:
                    print("variable unknown")

            ynormal_slice = NektarCSVSlice(
                U_ref=1,
                L_ref=0.25,
                rho_ref=1.2,
                area_ref=0.25 * 0.7,
                legend_label="Nektar++ Simulation",
            )

            try:
                ynormal_slice.import_csv_data(filename)
            except:
                filexists = False

        else:  #
            print("not implemented for Fidelity DES")

        if filexists == True:
            ## add cyclindrical coordinates
            if slice_name == "Y = -711.8mm":
                rho, phi = cart2pol(
                    ynormal_slice.Data["x"] - 0.0452, ynormal_slice.Data["z"] - 0.2853
                )
                ynormal_slice.Data["radius_rho"] = rho
                ynormal_slice.Data["angle"] = 180 / np.pi * phi

            ##line plot
            if slice_name == "Y = -250mm":
                x = ynormal_slice.Data["x"]
                xc = (x - np.min(x)) / ynormal_slice.L_ref
                fig1.add_trace(
                    go.Scatter(
                        x=xc,
                        y=ynormal_slice.Data[variable],
                        mode="markers",
                        name=sim_name,
                    )
                )
                fig1.update_layout(xaxis=dict(title="x/c [-]"))
            else:
                fig1.add_trace(
                    go.Scatter(
                        x=ynormal_slice.Data["angle"],
                        y=ynormal_slice.Data[variable],
                        mode="markers",
                        name=sim_name,
                    )
                )
                fig1.update_layout(xaxis=dict(title="Angle [°]"))

    fig1.update_layout(yaxis=dict(title=variable))

    return fig1
