from dash import html, dcc, callback, Output, Input
import plotly.express as px
import pandas as pd
from simulation_database import simulations_database, pointprobe_database
from PointProbeCharLES import *
from VortexPointProbes import VortexPointProbes
import plotly.graph_objects as go
import numpy as np
import scipy.signal
import scipy.io
from dash import State
import dash
from dash_extensions.javascript import assign as JsCode  # ✅ Correct import
from short_scripts.autocorrelation import *
import os


def get_list_all_available_point_probes(simulation_path):

    folder_path = simulation_path + "\probes"
    file_ending = ".README"  # Change this to your desired ending

    list_README_files = []

    df = pd.DataFrame(columns=["fullpath", "filename", "x", "y", "z"])

    for file in os.listdir(folder_path):
        if file.endswith(file_ending):
            full_path = os.path.join(folder_path, file)
            if os.path.isfile(full_path):
                # print(full_path)
                list_README_files.append(file)

                ##read file (and find coordinates)
                with open(full_path, "r") as file:
                    lines = file.readlines()
                    string = lines[2].split(" ")
                    x = float(string[1])
                    y = float(string[2])
                    z = float(string[3])

                # add new row
                df.loc[len(df)] = [full_path, os.path.basename(file.name), x, y, z]

    return df


layout = html.Div(
    [
        html.H3("Point Probe Analysis"),
        html.Div(
            [
                # Controls column (30%)
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    "Select Point Probe:",
                                    style={"marginRight": "10px", "fontWeight": "bold"},
                                ),
                                # dcc.Dropdown(
                                #    id='dropdown-selection-pointprobe',
                                #    placeholder="Choose a point probe",
                                #    style={'width': '100%', 'marginBottom': '20px'}
                                # )
                                dcc.Dropdown(
                                    pointprobe_database["Probe Name"],
                                    pointprobe_database["Probe Name"][0],
                                    id="dropdown-selection-pointprobe",
                                    multi=False,
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                dcc.Dropdown(
                                    ["U[0]", "U[1]", "U[2]"],
                                    "U[0]",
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
                                id="update-button2",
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
                    [dcc.Graph(id="pointprobe-graph1")],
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
                # html.Div([dcc.Graph(id='pointprobe-graph1')], style={'flex': 1, 'border': '1px solid black', 'padding': '10px'}),
                html.Div(
                    [dcc.Graph(id="pointprobe-graph2")],
                    style={"flex": 1, "border": "1px solid black", "padding": "10px"},
                ),
                html.Div(
                    [dcc.Graph(id="pointprobe-graph3")],
                    style={"flex": 1, "border": "1px solid black", "padding": "10px"},
                ),
            ],
            style={"display": "flex", "gap": "10px"},
        ),
    ]
)


# Example callback (if needed)
@callback(
    Output("pointprobe-graph1", "figure"),
    Output("pointprobe-graph2", "figure"),
    Output("pointprobe-graph3", "figure"),
    Input("update-button2", "n_clicks"),  # Only trigger on button click
    State("dropdown-selection-list-simulations", "value"),
    State("dropdown-selection-pointprobe", "value"),
    State("dropdown-selection-variable", "value"),
)
def update_pointprobe_graph(n_clicks, list_sim_name, pointprobename, variable):

    print("update point probes")

    fig1 = go.Figure()
    fig2 = go.Figure()
    fig3 = go.Figure()
    fig4 = go.Figure()
    for i in range(len(list_sim_name)):
        print(i)
        sim_name = list_sim_name[i]
        time_normalized, data, data_exist = read_pointprobe(
            sim_name, pointprobename, variable
        )
        if data_exist == True:
            ##Line plot
            fig1.add_trace(
                go.Scatter(x=time_normalized, y=data, mode="lines", name=sim_name)
            )

            ## spectrum plot
            sampling_timestep_CTU = time_normalized[1] - time_normalized[0]
            (strouhal, S) = scipy.signal.welch(
                data, 1 / sampling_timestep_CTU, nperseg=int(len(data) / 3)
            )
            fig2.add_trace(
                go.Scatter(x=strouhal[1:], y=S[1:], mode="lines", name=sim_name)
            )

            ## histogram
            # points = np.linspace(min_,max_,100)
            fig3.add_trace(
                go.Histogram(
                    x=data, histnorm="probability density", nbinsx=100, name=sim_name
                )
            )

    # fig = px.line(x=[1,2,3], y=[1,2,3])
    fig2.add_trace(
        go.Scatter(
            x=strouhal[1:], y=pow(strouhal[1:], -5 / 3), mode="lines", name="-5/3"
        )
    )

    fig1.update_layout(
        xaxis=dict(title="CTUs [-]", anchor="y"), yaxis=dict(title=variable)
    )

    fig2.update_layout(
        xaxis=dict(type="log", title="Strouhal [-]", anchor="y"),
        yaxis=dict(
            type="log",
            title="Power spectral density",
            tickformat=".1e",
            exponentformat="e",
            showexponent="all",
        ),
    )

    fig3.update_layout(
        yaxis=dict(title="Prob. Density", anchor="y"), xaxis=dict(title=variable)
    )

    return fig1, fig2, fig3


def read_pointprobe(sim_name, pointprobename, variable):
    print("\n Reading point probes")

    simulation_path = simulations_database.loc[
        simulations_database["SimulationName"] == sim_name
    ].iloc[0]["Path"]
    solver = simulations_database.loc[
        simulations_database["SimulationName"] == sim_name
    ].iloc[0]["Solver"]

    if solver == "CharLES":
        filename = (
            simulation_path
            + "/"
            + pointprobe_database.loc[
                pointprobe_database["Probe Name"] == pointprobename
            ].iloc[0]["CharLES file"]
        )
    else:
        print(
            pointprobe_database.loc[
                pointprobe_database["Probe Name"] == pointprobename
            ].iloc[0]["Nektar file"]
        )
        filename = (
            simulation_path
            + "/"
            + pointprobe_database.loc[
                pointprobe_database["Probe Name"] == pointprobename
            ].iloc[0]["Nektar file"]
            + "_data.csv"
        )

    print(filename)
    # if os.path.isfile(filename) == False: #if filename doesn't exist
    #    filename = None
    data_exist = False
    time_normalized = 0
    data = 0

    if solver == "CharLES":
        try:
            if "main_vortex" in filename or "footpalte_vortex" in filename:
                print("probename ", pointprobename)
                probes = VortexPointProbes()
                probes.import_probes_README(filename + ".README")
                probes.import_variable(variable)
                probe_idx = pointprobename.split("-")[1]
                time_normalized = probes.Data[variable]["time"] / probes.CTU
                data = probes.Data[variable][f"{probe_idx}"]
                data_exist = True
            else:
                pointprobe = PointProbeCharLES(
                    U_ref=12.5,
                    L_ref=0.25,
                    rho_ref=1.2,
                    area_ref=0.25 * 0.7,
                    legend_label="CharLES Simulation",
                )
                pointprobe.import_point_probe(
                    filename, variable, simulation_name="CharLES Simulation"
                )
                time_normalized = pointprobe.data["time"] / pointprobe.CTU
                data = pointprobe.data[variable]
                data_exist = True
                print("imported point probe data")
        except:
            print("failed to import")
            data_exist = False
    elif solver == "Nektar++":
        try:
            pointprobe = pd.read_csv(filename)
            time_normalized = (pointprobe["time"] - pointprobe["time"][0]) / 0.25
            pointprobe.rename(
                columns={"u": "Norm. Ux", "v": "Norm. Uy", "w": "Norm. Uz"},
                inplace=True,
            )
            data = 12.5 * pointprobe["Norm. Ux"]
            data_exist = True
        except:
            print("did not find associated Nektar++ point probe")
            data_exist = False

    else:
        print("not imported")

    return time_normalized, data, data_exist


@callback(
    Output("dropdown-selection-pointprobe", "options"),
    Input(
        "dropdown-selection-list-simulations", "value"
    ),  # This comes from main app layout
)
def update_point_probe_options(list_sim_name):
    sim_name = list_sim_name[0]

    if sim_name is None:
        return []

    # Get simulation path
    simulation_path = simulations_database.loc[
        simulations_database["SimulationName"] == sim_name, "Path"
    ].iloc[0]

    """
    df = get_list_all_available_point_probes(simulation_path)

    # Return dropdown options: label with filename + coords, value as filename
    return [
        {
            'label': f"{row['filename']} (x={row['x']}, y={row['y']}, z={row['z']})",
            'value': row['filename']
        }
        for _, row in df.iterrows()
    """
    # Return dropdown options: label with filename + coords, value as filename
    return [
        {
            "label": f"{row['Probe Name']} (x={row['x']:.3f}, y={row['y']:.3f}, z={row['z']:.3f})",
            "value": row["Probe Name"],
        }
        for _, row in pointprobe_database.iterrows()
    ]
