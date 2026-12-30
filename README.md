![build](https://github.com/joel-becker/financial-life/actions/workflows/python-app.yml/badge.svg)


# financial-life

This project is a web app that visualizes the financial life of a user given relevant inputs.

## Installation and Setup

You need Python 3.12 or later.

1. Clone this repository to your local machine.
2. Navigate to the project directory.
3. Install the required Python packages using pip:
    ```
    pip install -r requirements.txt
    ```
4. Run the Streamlit app:
    ```
    streamlit run app.py
    ```

## Usage

Set your age, tax region, income, spending, investments and retirement plans under Parameters. The charts under Results update as you change them, and you can choose which variables to plot. Amounts are in today's money: pounds for the UK, dollars elsewhere.

"Generate Financial Advice" compares your plan with nearby ones, such as retiring two years later, and shows which make the most difference.

The same inputs always give the same results, because the simulation uses a fixed random seed.

## Development

Run the tests with `python -m pytest`. They include running the whole app without a browser.

`requirements.in` lists the packages the project uses, and `requirements.txt` pins exact versions of everything. After editing `requirements.in`, or to upgrade, run:

```
uv pip compile requirements.in -o requirements.txt --universal --python-version 3.12 --upgrade
```

Results are cached by input, so after editing the code in `models/`, press `c` in the running app to clear the cache.

`python get_data.py` plots past real returns of the US stock market. It needs a `FRED_API_KEY` environment variable, and the app doesn't use it.

## License

MIT
