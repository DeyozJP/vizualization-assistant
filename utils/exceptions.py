class NoFileFoundException(Exception):
    """ Raises an exception when user does not uploads the file ask query about the visualization"""
    pass


class NoColumnFoundException(Exception):
    """ Raises an exception if the columns in requested by the user ot parsed by the LLM
    not in the dataframe"""
    def __init__(self, message, available_columns=None):
        super().__init__(message)
        self.available_columns = available_columns or []

class NoChartFoundError(Exception):
    """Raises an exception if the chart requested by the user is not supported"""
    def __init__(self, message, supported_charts):
        super().__init__(message)
        self.supported_charts = supported_charts or []

class MissingChartException(Exception):
    """Raises an exception if the charttype is not clearly pardes"""
    pass

class ClearChartException(Exception):
    """Raises an exception if user asked to remove the chart"""
    pass

class NoValueFoundException(Exception):
    """raised an exception is user asked irrelavant values in filter"""
    pass
