# Local Token Prices

Place offline token price files in this directory using the token mint as the
filename:

```text
<mint>.csv
```

Each CSV must contain:

```csv
timestamp,price
1700000000,0.125
1700086400,0.138
```

`timestamp` is Unix time in seconds and `price` is a positive floating-point
value. The application does not download or invent missing price data.
