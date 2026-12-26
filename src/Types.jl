export SignedReal

abstract type LinearOperator <: Any end
abstract type DiscreteOperator <: LinearOperator end

abstract type StructuredType <: Any end

"""
    SignedReal

The (type) union of `AbstractFloat`, `Signed`, and `Rational{<:Signed}`. It is a type 
alias for the real-number types whose instances are closed under negation (`x -> -x`). 
Hence, `Bool`, `Unsigned`, and `Rational{<:Unsigned}` are excluded.

!!! info
    The default printing format of `SignedReal` (controlled by Julia) is not the text 
    literal of its name:
    ```jldoctest
    julia> SignedReal
    Union{AbstractFloat, Signed, Rational{<:Signed}}
    ```
"""
const SignedReal = Union{AbstractFloat, Signed, Rational{<:Signed}}

const IntegerOrRational{T<:Integer} = Union{T, Rational{T}}

const RealOrComplex{RN<:Real} = Union{RN, Complex{RN}}

const SRealOrComplex{SR<:SignedReal} = Union{SR, Complex{SR}}

const FloatOrComplex{FN<:AbstractFloat} = SRealOrComplex{FN}

const BitUInteger = Union{UInt8, UInt16, UInt32, UInt64, UInt128}

const BitSInteger = Union{Int8, Int16, Int32, Int64, Int128}

const BitTInteger = Union{BitSInteger, BitUInteger, Bool} #> Bit-type integer

const BuiltinInteger = Union{BitTInteger, BigInt}

const IEEE754Float = Union{Float16, Float32, Float64}

const SameTypePair{T} = Pair{T, T}

const MissingOr{T} = Union{Missing, T}

const NonEmptyTuple{T, M} = Tuple{T, Vararg{T, M}}

const AbstractCallable = Union{Function, Type}

const Interface = Union{AbstractCallable, Module}


#> Necessary to avoid reconstruction of `Complex{<:BitSInteger}` on every runtime evaluation
const ComplexBitSInteger{T<:BitSInteger} = Complex{T}
const ComplexBitTInteger{T<:BitTInteger} = Complex{T}

#> Pre-declared functions for forward referencing in docstrings <#
function toAdjoint end #> From Operations.jl


#> Functions that direct manipulate types
function accurateConvert(::Type{BigFloat}, num::Rational)
    n = numerator(num)
    #> Keep both integers exact so only the quotient is rounded
    BigFloat(n; precision=ndigits(n, base=2)) / big(denominator(num))
end

function accurateConvert(::Type{Complex{T}}, num::Complex) where {T<:Real}
    x, y = reim(num)
    Complex{T}(accurateConvert(T, x), accurateConvert(T, y))
end

accurateConvert(::Type{Complex{T}}, num::Real) where {T<:Real} = 
Complex{T}(accurateConvert(T, num))

function accurateConvert(::Type{T}, num::Complex) where {T<:Real}
    isreal(num) ? accurateConvert(T, real(num)) : convert(T, num)
end

accurateConvert(::Type{T}, num) where {T} = convert(T, num)

accurateConvert(::Type{AbstractFloat}, num::T) where {T<:Real} = 
accurateConvert(float(T), num)

function accurateConvert(::Type{Memory{T}}, src::Memory) where {T}
    src isa Memory{T} ? src : genMemory(T, src)
end