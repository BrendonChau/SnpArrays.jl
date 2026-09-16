# API Reference

```@index
Pages = ["api.md"]
```

## Exported names

```@autodocs
Modules = [SnpArrays]
Private = false
```

## Other functions

These are methods of functions from other packages, or need the `SnpArrays.`
prefix.

```@autodocs
Modules = [SnpArrays]
Public = false
Filter = f -> f in (SnpArrays.filter, SnpArrays.simulate, SnpArrays.maf!, SnpArrays.minorallele!, Base.convert, Base.copyto!, SnpArrays.mul!)
```
