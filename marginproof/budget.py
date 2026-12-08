def box_budget(limit):
    if type(limit) is not int or limit < 1:
        raise ValueError('box budget must be a positive integer')
    return limit
