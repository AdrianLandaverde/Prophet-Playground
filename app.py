import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from utils import plot_prophet_forecast, plot_prophet_components, clean_data, create_prophet_model, make_forecast
import pandas as pd
import base64
import io

# Initialize the Dash app with a Bootstrap theme
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# Global variable to store the uploaded dataframe
df_data = None

# Dummy data for graphs
def create_dummy_line_chart():
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[1, 2, 3, 4, 5],
        y=[10, 15, 13, 17, 20],
        mode='lines+markers',
        name='Forecast'
    ))
    fig.update_layout(
        title="Time Series Forecast",
        xaxis_title="Time Period",
        yaxis_title="Value",
        template="plotly_white",
        height=400
    )
    return fig

def create_dummy_bar_chart():
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=['Q1', 'Q2', 'Q3', 'Q4'],
        y=[25, 30, 28, 35],
        marker_color='indianred'
    ))
    fig.update_layout(
        title="Summary Metrics",
        xaxis_title="Quarter",
        yaxis_title="Value",
        template="plotly_white",
        height=400
    )
    return fig

# Create the layout
app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.H1("Analytics Dashboard", className="text-center mb-4 mt-4"),
            html.Hr()
        ])
    ]),
    
    # Tabs for input parameters
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("Settings", className="mb-0")),
                dbc.CardBody([
                    dbc.Tabs([
                        dbc.Tab(
                            html.Div([
                                ##Add the following: File loader, date picker (end date), date column selector, value column selector, country selector
                                html.Div([
                                    dbc.Label("Upload Data File"),
                                    dcc.Upload(
                                        id='upload-data',
                                        children=html.Div([
                                            'Drag and Drop or ',
                                            html.A('Select Files')
                                        ]),
                                        style={
                                            'width': '100%',
                                            'height': '60px',
                                            'lineHeight': '60px',
                                            'borderWidth': '1px',
                                            'borderStyle': 'dashed',
                                            'borderRadius': '5px',
                                            'textAlign': 'center',
                                            'margin-bottom': '10px'
                                        },
                                        multiple=False,
                                        accept='.csv'
                                    ),
                                    html.Div(id='upload-feedback', style={'margin-bottom': '10px'}),
                                    dbc.Label("Select Date Column"),
                                    dcc.Dropdown(
                                        id='date-column-dropdown',
                                        options=[],
                                        placeholder="Select date column",
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Select Value Column"),
                                    dcc.Dropdown(
                                        id='value-column-dropdown',
                                        options=[],
                                        placeholder="Select value column",
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Select Date Frequency"),
                                    dcc.Dropdown(
                                        id='date-frequency-dropdown',
                                        options=[
                                            {'label': 'Daily', 'value': 'D'},
                                            {'label': 'Weekly', 'value': 'W'},
                                            {'label': 'Monthly', 'value': 'MS'},
                                            {'label': 'Quarterly', 'value': 'Q'}
                                        ],
                                        placeholder="Select date frequency",
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Number of Periods to Forecast"),
                                    dbc.Input(
                                        id='periods-input',
                                        type='number',
                                        min=1,
                                        step=1,
                                        value=30,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Select Country"),
                                    dcc.Dropdown(
                                        id='country-dropdown',
                                        options=[],
                                        placeholder="Select country",
                                        style={'margin-bottom': '10px'}
                                    )
                                ])
                            ]),
                            label="Data Settings",
                            tab_id="tab-1"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.Div([
                                    dbc.Label("Changepoint Prior Scale"),
                                    dbc.Input(
                                        id='changepoint-prior-scale',
                                        type='number',
                                        value=0.05,
                                        min=0,
                                        step=0.01,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Seasonality Prior Scale"),
                                    dbc.Input(
                                        id='seasonality-prior-scale',
                                        type='number',
                                        value=10.0,
                                        min=0,
                                        step=0.1,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Holidays Prior Scale"),
                                    dbc.Input(
                                        id='holidays-prior-scale',
                                        type='number',
                                        value=10.0,
                                        min=0,
                                        step=0.1,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Seasonality Mode"),
                                    dcc.Dropdown(
                                        id='seasonality-mode-dropdown',
                                        options=[
                                            {'label': 'Additive', 'value': 'additive'},
                                            {'label': 'Multiplicative', 'value': 'multiplicative'}
                                        ],
                                        value='additive',
                                        style={'margin-bottom': '10px'}
                                    )
                                ])
                            ]),
                            label="Basic Parameters",
                            tab_id="tab-2"
                        ),
                        dbc.Tab(
                            #Add advanced parameters: changepoint range (number between 0 and 1), growth (dropdown: linear, logistic, flat), weekly seasonality (toggle), yearly seasonality (toggle), daily seasonality (toggle)
                            html.Div([
                                html.Div([
                                    dbc.Label("Changepoint Range"),
                                    dbc.Input(
                                        id='changepoint-range',
                                        type='number',
                                        value=0.8,
                                        min=0,
                                        max=1,
                                        step=0.01,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Label("Growth"),
                                    dcc.Dropdown(
                                        id='growth-dropdown',
                                        options=[
                                            {'label': 'Linear', 'value': 'linear'},
                                            {'label': 'Logistic', 'value': 'logistic'},
                                            {'label': 'Flat', 'value': 'flat'}
                                        ],
                                        value='linear',
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Checklist(
                                        options=[
                                            {"label": "Enable Yearly Seasonality", "value": 1},
                                        ],
                                        value=[1],
                                        id="yearly-seasonality-checklist",
                                        switch=True,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Checklist(
                                        options=[
                                            {"label": "Enable Weekly Seasonality", "value": 1},
                                        ],
                                        value=[],
                                        id="weekly-seasonality-checklist",
                                        switch=True,
                                        style={'margin-bottom': '10px'}
                                    ),
                                    dbc.Checklist(
                                        options=[
                                            {"label": "Enable Daily Seasonality", "value": 1},
                                        ],
                                        value=[],
                                        id="daily-seasonality-checklist",
                                        switch=True,
                                        style={'margin-bottom': '10px'}
                                    )
                                ])
                            ]),
                            label="Advanced Parameters",
                            tab_id="tab-3"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.P("Outliers options coming soon", className="text-muted text-center mt-4")
                            ]),
                            label="Outliers",
                            tab_id="tab-4"
                        ),
                        dbc.Tab(
                            html.Div([
                                html.P("Export settings coming soon", className="text-muted text-center mt-4")
                            ]),
                            label="Export",
                            tab_id="tab-5"
                        ),
                    ], id="tabs", active_tab="tab-1")
                ])
            ], className="mb-4")
        ])
    ]),
    
    # Calculate Button
    dbc.Row([
        dbc.Col([
            dbc.Button(
                "Calculate",
                id="calculate-button",
                color="primary",
                size="lg",
                className="w-100 mb-4"
            )
        ], width=12, lg=6, className="mx-auto")
    ]),
    
    # Results Section with Graphs
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("Results", className="mb-0")),
                dbc.CardBody([
                    dbc.Row([
                        # Main Graph (width 8)
                        dbc.Col([
                            dcc.Loading(
                                id="loading-main",
                                type="default",
                                children=[
                                    dcc.Graph(
                                        id='main-graph',
                                        figure={}
                                    )
                                ]
                            )
                        ], width=12, lg=8),
                        
                        # Secondary Graph (width 4)
                        dbc.Col([
                            dcc.Loading(
                                id="loading-secondary",
                                type="default",
                                children=[
                                    dcc.Graph(
                                        id='secondary-graph',
                                        figure={}
                                    )
                                ]
                            )
                        ], width=12, lg=4)
                    ])
                ])
            ])
        ])
    ]),
    
    # Footer
    dbc.Row([
        dbc.Col([
            html.Hr(className="mt-4"),
            html.P("Dashboard v1.0", className="text-center text-muted mb-4")
        ])
    ])
], fluid=True, className="px-4")

# Callback to handle file upload and update dropdowns
@app.callback(
    Output('upload-feedback', 'children'),
    Output('date-column-dropdown', 'options'),
    Output('value-column-dropdown', 'options'),
    Input('upload-data', 'contents'),
    State('upload-data', 'filename'),
    prevent_initial_call=True
)
def update_output(contents, filename):
    global df_data
    
    if contents is None:
        return '', [], []
    
    try:
        # Parse the uploaded file
        content_type, content_string = contents.split(',')
        decoded = base64.b64decode(content_string)
        
        # Check if file is CSV
        if not filename.endswith('.csv'):
            return dbc.Alert("Error: Please upload a CSV file only.", color="danger"), [], []
        
        # Read the CSV file
        df_data = pd.read_csv(io.StringIO(decoded.decode('utf-8')))
        
        # Get column names for dropdowns
        column_options = [{'label': col, 'value': col} for col in df_data.columns]
        
        # Success feedback
        feedback = dbc.Alert(
            f"Success! File '{filename}' uploaded successfully. {len(df_data)} rows and {len(df_data.columns)} columns loaded.",
            color="success"
        )
        
        return feedback, column_options, column_options
        
    except Exception as e:
        # Error feedback
        error_msg = dbc.Alert(
            f"Error processing file: {str(e)}",
            color="danger"
        )
        return error_msg, [], []
    
#Callback button that receives all the inputs and outputs the graphs
@app.callback(
    Output('main-graph', 'figure'),
    Output('secondary-graph', 'figure'),
    Input('calculate-button', 'n_clicks'),
    State('date-column-dropdown', 'value'),
    State('value-column-dropdown', 'value'),
    State('date-frequency-dropdown', 'value'),
    State('periods-input', 'value'),
    State('country-dropdown', 'value'),
    State('changepoint-prior-scale', 'value'),
    State('seasonality-prior-scale', 'value'),
    State('holidays-prior-scale', 'value'),
    State('seasonality-mode-dropdown', 'value'),
    State('changepoint-range', 'value'),
    State('growth-dropdown', 'value'),
    State('yearly-seasonality-checklist', 'value'),
    State('weekly-seasonality-checklist', 'value'),
    State('daily-seasonality-checklist', 'value'),
    prevent_initial_call=True
)
def update_graphs(n_clicks, date_col, value_col, date_freq, periods, country_code,
                changepoint_prior_scale, seasonality_prior_scale, holidays_prior_scale,
                seasonality_mode, changepoint_range, growth,
                yearly_seasonality, weekly_seasonality, daily_seasonality):
    global df_data
    
    if df_data is None or date_col is None or value_col is None:
        return {}, {}
    
    # Clean the data
    df_clean = clean_data(df_data, date_col, value_col)
    
    # Prepare Prophet parameters
    prophet_params = {
        'changepoint_prior_scale': changepoint_prior_scale,
        'seasonality_prior_scale': seasonality_prior_scale,
        'holidays_prior_scale': holidays_prior_scale,
        'seasonality_mode': seasonality_mode,
        'changepoint_range': changepoint_range,
        'growth': growth,
        'yearly_seasonality': bool(yearly_seasonality),
        'weekly_seasonality': bool(weekly_seasonality),
        'daily_seasonality': bool(daily_seasonality)
    }
    
    # Create and fit the Prophet model
    model = create_prophet_model(df_clean, prophet_params, country_code)
    
    # Make forecast
    forecast = make_forecast(model, periods, date_freq)
    
    # Generate plots
    main_fig = plot_prophet_forecast(model, forecast)
    secondary_fig = plot_prophet_components(model, forecast)
    
    return main_fig, secondary_fig

if __name__ == '__main__':
    app.run(debug=True)
