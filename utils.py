import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly

def clean_data(df, date_column, value_column):
    """
    Cleans the input DataFrame by handling missing values and ensuring correct data types.

    Parameters:
    df (pd.DataFrame): The input DataFrame to clean.
    date_column (str): The name of the date column.
    value_column (str): The name of the value column.

    Returns:
    pd.DataFrame: The cleaned DataFrame.
    """
    
    df= df.rename(columns={date_column: 'ds', value_column: 'y'})
    
    # Convert date column to datetime
    df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
    
    # Convert value column to numeric
    df['y'] = pd.to_numeric(df['y'], errors='coerce')
    
    df= df[['ds', 'y']].dropna()
    
    #Group by date and sum values, handling NaNs
    df= df.groupby('ds', as_index=False)['y'].sum(min_count=1)

    # Sort by date
    df = df.sort_values(by='ds').reset_index(drop=True)

    return df

def create_prophet_model(df, dict_params, country_code=None):
    """
    Creates and fits a Prophet model based on the input DataFrame and parameters.

    Parameters:
    df (pd.DataFrame): The input DataFrame with 'ds' and 'y' columns.
    dict_params (dict): A dictionary of parameters for the Prophet model.

    Returns:
    Prophet: The fitted Prophet model.
    """
    
    model = Prophet(**dict_params)
    if country_code:
        model.add_country_holidays(country_name=country_code)
    model.fit(df)
    
    return model

def make_forecast(model, periods, freq):
    """
    Makes a forecast using the fitted Prophet model.

    Parameters:
    model (Prophet): The fitted Prophet model.
    periods (int): The number of periods to forecast.
    freq (str): The frequency of the forecast (e.g., 'D' for daily).

    Returns:
    pd.DataFrame: The forecasted DataFrame.
    """
    
    future = model.make_future_dataframe(periods=periods, freq=freq)
    forecast = model.predict(future)
    
    return forecast

def plot_prophet_forecast(model, forecast):
	""" Plot the forecast of a Prophet model with all the information

	Args:
		model (Prophet): Trained Prophet model
		forecast (pd.DataFrame): Forecasted values
	"""
    # Use base plotly to plot the forecast
	fig= plot_plotly(model, forecast, changepoints=True)

	fig.add_shape(type='line', x0=model.history_dates.iloc[-1], y0=0, x1=model.history_dates.iloc[-1], y1=1, line=dict(color='black', width=1, dash='dot'), yref='paper')
	fig.add_annotation(x=model.history_dates.iloc[-1], y=1, xref='x', yref='paper', text='Last actual', showarrow=True, arrowhead=1)

	# Format figure with responsive width
	fig.update_layout(
		showlegend=True, 
		title='Prophet Forecast',
		autosize=True,
		width=None,
		height=500,
		margin=dict(l=50, r=50, t=80, b=50)
	)
	fig.data[0].name = 'Actual Data'
	fig.data[1].name = 'Lower Predicted values'
	fig.data[2].name = 'Predicted values'
	fig.data[3].name = 'Upper Predicted values'
	fig.data[4].name = 'Changepoints'
	return fig

def plot_prophet_components(model, forecast):
    """ Plot the components of a Prophet model with all the information

    Args:
        model (Prophet): Trained Prophet model
        forecast (pd.DataFrame): Forecasted values
    """
    # Use base plotly to plot the forecast components
    fig= plot_components_plotly(model, forecast)

    fig.update_layout(
        title='Prophet Forecast Components',
        autosize=True,
        width=None,
        height=800,
        margin=dict(l=50, r=50, t=80, b=50)
    )
    
    return fig
