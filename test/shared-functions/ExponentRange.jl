using MPFR_jll: libmpfr


#> Only tests change the exponent limits. Use the public MPFR setters from the 
#> library shipped with Julia and restore the original limits even on an exception.
function withExponentRange(f; emin=nothing, emax=nothing)
    #> MPFR normalizes the significand to [1/2, 1), Julia to [1, 2).
    lo = exponent(floatmin(BigFloat)) + 1
    hi = exponent(floatmax(BigFloat)) + 1
    a = isnothing(emin) ? lo : emin
    b = isnothing(emax) ? hi : emax
    lo <= a <= b <= hi || throw(ArgumentError("Expected a narrower exponent range."))

    function setLower(e)
        iszero(@ccall libmpfr.mpfr_set_emin(e::Clong)::Cint) || error("Invalid emin.")
    end
    function setUpper(e)
        iszero(@ccall libmpfr.mpfr_set_emax(e::Clong)::Cint) || error("Invalid emax.")
    end

    try
        a == lo || setLower(a)
        b == hi || setUpper(b)
        f()
    finally
        b == hi || setUpper(hi)
        a == lo || setLower(lo)
    end
end
