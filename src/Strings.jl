export PauliStr, @pauli_str, indexSite, PauliSum, countSites, countWeight, isCanonical, 
       canonicalize!, curtail, sanitize!, shift!, paste!, stamp!, reframe, compareSites, 
       indexTerm, listTerms, setCoeff!, countStrings, isHermitian, isIdentity, toPauliStr, 
       sumCoeffs

public absorbPhases!, sortStrings!

"""
    PauliStr <: $(DiscreteOperator|>repr)

An element of the `n`-site Pauli group, stored in the symplectic `x`-`z`
representation: two bit-packed `Memory{UInt}` buffers plus an overall phase.

Specifically, each element ``\\hat{P}_m`` is represented by 

```math
\\hat{P}_m = (\\hat{\\sigma}_1 \\otimes \\hat{\\sigma}_2 \\otimes \\cdots \\otimes 
              \\hat{\\sigma}_n) \\, \\mathtt{phase}, 
```

where ``\\hat{\\sigma}_k`` is a single-site Pauli encoded as a pair of bits specified by 
the `k`-th bits of the ``x``-component and ``z``-component buffers (each as one contiguous 
bitstring),

```math
(x_k, z_k) \\mapsto \\hat{\\sigma}_k: \\quad (0, 0) \\mapsto \\hat{I}, \\quad
(0, 1) \\mapsto \\hat{Z}, \\quad (1, 0) \\mapsto \\hat{X}, \\quad (1, 1) \\mapsto \\hat{Y};
```

and `phase` is the complex coefficient encoded by `.phase::`[`PhaseFactor`](@ref) and can 
be evaluated through [`evalPhase(::PauliStr)`](@ref) to yield one of values: `+1`, `+im`, 
`-1`, and `-im`. Carrying the phase coefficient keeps `PauliStr` a member of the Pauli 
group under multiplication. The phase generated when two `PauliStr` are multiplied is 
absorbed into the result's `.phase`.

# Bit layout
With `w = 8 * sizeof(UInt)` bits per word (entry of bit-packed `Memory{UInt}`), the 
`k`-th (1-based) site of every `PauliStr` occupies the `(k - 1) % w`-th bit of word 
`cld(k, w)` in each buffer, least-significant bit first (i.e., right-to-left in each word, 
from word `i` to word `i+1`).

# Properties
- `.x::Memory{UInt}`: ``x``-component buffer, where bit `k` is set to ``1`` iff 
  ``\\hat{\\sigma}_k \\in \\{\\hat{X}, \\hat{Y}\\}``.
- `.z::Memory{UInt}`: ``z``-component buffer, where bit `k` is set to ``1`` iff 
  ``\\hat{\\sigma}_k \\in \\{\\hat{Z}, \\hat{Y}\\}``.
- `.phase::PhaseFactor`: phase information such that `im^Int(.phase)` returns one of the 
  four overall phase coefficients.
- `.n::Int`: the number of sites (i.e., the "site count") the string explicitly acts on. 

!!! note "Sanitized strings"
    A string `str::PauliStr` is **sanitized** iff all bits beyond site `str.n` are zero in 
    both `str.x` and `str.z`. A collection of strings is sanitized iff every string in it 
    is sanitized. All `PauliStr` constructors shown below return sanitized strings. Unless 
    documented otherwise, operations on Pauli strings assume they are sanitized.

    !!! warning
        Direct modifications of field `.z` or `.x` of a `str::PauliStr` is discouraged as 
        it can leave `str` unsanitized (i.e., causing the padding bits to be non-zero) and 
        silently change the results of subsequent operations. To restore a sanitized 
        string, call [`sanitize!(str)`](@ref `sanitize!`).

# Equality
Two `PauliStr` compare equal under `==` if and only if their corresponding fields compare 
equal under `isequal`. `isequal(::PauliStr, ::PauliStr)` falls back to this `==` method.

!!! info
    Any binary operation that combines two `PauliStr` explicitly acting on different 
    numbers of sites (e.g., [`$(mul|>repr)`](@ref), [`checkCommute`](@ref)) follows the 
    implicit identity-padding convention: the string with the smaller site count is treated 
    as if temporarily promoted to the larger site count by tensoring single-site identities 
    onto its unrepresented sites (with the site index increasing from left to right),

    ```math
    \\hat{P}_m \\mapsto \\hat{P}_m \\otimes \\hat{I} \\otimes \\cdots \\otimes \\hat{I},
    ```

    without mutating either input. Under this convention, a zero-site `PauliStr` 
    (`.n == 0`, with `.x` and `.z` holding no words) represents `phase` times an identity 
    operator that does not act on any specific site. It is the default representation for 
    the multiplicative unit of the Pauli group up to its `.phase`, composable with a string 
    of any site count. Consequently a zero-site `PauliStr` is only equal (as defined by 
    `==`, and correspondingly `hash` and `isless`) to another zero-site `PauliStr` carrying 
    the same phase, and NOT to an explicit all-identity string on `.n > 0` sites, even 
    though the two act identically under the padding convention.

≡≡≡ Constructors ≡≡≡

    PauliStr(xWords::AbstractVector{UInt}, zWords::AbstractVector{UInt}, 
             phase::PhaseFactor, nSite::Integer=8*sizeof(UInt)*length(xWords)) -> 
    PauliStr

Construct a `PauliStr` on `nSite` sites from the bit-packed components, `xWords` and 
`zWords`, which must have the same length. The layouts of `xWords` and `zWords` should 
follow the layout for fields `.x` and `.z` of `PauliStr`, respectively. 
`phase::`[`PhaseFactor`](@ref) assigns the value of field `.phase`. `nSite` assigns the 
value of field `.n`, which by default is set to the inputs' full capacity, 
`8 * sizeof(UInt) * length(xWords)`. `nSite` may fall on either side of that capacity: when 
it is smaller, only the leading `cld(nSite, 8 * sizeof(UInt))` words of each input are 
taken — any surplus words are ignored, and the bits above site `nSite` in the last taken 
word are cleared; when it is larger, every site past the capacity (up to `nSite`) carries 
the identity. The components are copied into freshly allocated buffers, so the returned 
`PauliStr` does not reference `xWords` or `zWords`.

    PauliStr(list::AbstractVector{PauliSym}, phase::PhaseFactor=PhaseFactor(0)) -> PauliStr

Build a `PauliStr` from a per-site list of Pauli symbols, one [`PauliSym`](@ref) (`symI`, 
`symZ`, `symX`, `symY`) per site, with `list[i]` acting on site `i`. The resulting string 
spans `length(list)` sites. `phase::`[`PhaseFactor`](@ref) determines the phase attached to 
the Pauli string (as `im^Int(.phase)`), which by default is `+1`.

    PauliStr(nSite::Integer=0, siteOp::PauliSym=symI, 
             phase::PhaseFactor=PhaseFactor(0)) -> PauliStr

Build a uniform `PauliStr` on `nSite` sites in which every site carries the same 
single-site Pauli `siteOp::`[`PauliSym`](@ref). `nSite` must be non-negative. 
`phase::`[`PhaseFactor`](@ref) determines the phase attached to the Pauli string (as 
`im^Int(.phase)`), which by default is `+1`.

    PauliStr(pStr::PauliStr, nSite::Integer=pStr.n, phase::PhaseFactor=pStr.phase) -> 
    PauliStr

Construct a copy of `pStr` rebuilt to explicitly act on `nSite` sites, which by default 
preserves the site count of `pStr`. The copy is sanitized even if `pStr` is unsanitized. 
When `nSite > pStr.n`, all added sites carry the identity. When `nSite < pStr.n`, 
the sites above `nSite` are cropped away. `phase` assigns the value of field `.phase`. The 
returned `PauliStr` holds freshly allocated buffers and does not reference `pStr`.
"""
mutable struct PauliStr <: DiscreteOperator
    const x::Memory{UInt}
    const z::Memory{UInt}
    phase  ::PhaseFactor
    const n::Int

    function PauliStr(nSite::Integer=0, siteOp::PauliSym=symI, phase::PhaseFactor=posRea)
        nSiteInt = toBitIntData(nSite, :nSite)
        nSiteInt < 0 && throw(DomainError(nSite, "`nSite` must be non-negative."))
        nSitePerWord = 8 * sizeof(UInt)
        nWord = cld(nSiteInt, nSitePerWord)
        allOneBits = ~zero(UInt) #> Same as `typemax(UInt)`
        xEle = (siteOp == symX || siteOp == symY) ? allOneBits : zero(UInt)
        zEle = (siteOp == symZ || siteOp == symY) ? allOneBits : zero(UInt)
        xStr = Memory{UInt}(undef, nWord); fill!(xStr, xEle)
        zStr = Memory{UInt}(undef, nWord); fill!(zStr, zEle)

        #> Sanitize the newly allocated string
        new(xStr, zStr, phase, nSiteInt) |> sanitize!
    end

    function PauliStr(xWords::AbstractVector{UInt}, zWords::AbstractVector{UInt}, 
                      phase::PhaseFactor, nSite::Integer=8*sizeof(UInt)*length(xWords))
        nSiteInt = toBitIntData(nSite, :nSite)
        nSiteInt < 0 && throw(DomainError(nSite, "`nSite` must be non-negative."))
        maxWordNum = length(xWords)
        if maxWordNum != length(zWords)
            throw(ArgumentError("`xWords` and `zWords` must have the same length."))
        end
        #> Ensure string fields are not linked to inputs
        nWord = cld(nSiteInt, 8sizeof(UInt))
        xStr = Memory{UInt}(undef, nWord)
        zStr = Memory{UInt}(undef, nWord)

        #> Zero only the words above the loaded prefix
        nWordLoad = min(nWord, maxWordNum)
        @inbounds for i in (nWordLoad + 1):nWord; xStr[begin+i-1] = zero(UInt) end
        @inbounds for i in (nWordLoad + 1):nWord; zStr[begin+i-1] = zero(UInt) end

        copyto!(xStr, firstindex(xStr), xWords, firstindex(xWords), nWordLoad)
        copyto!(zStr, firstindex(zStr), zWords, firstindex(zWords), nWordLoad)

        #> Sanitize the newly allocated string
        new(xStr, zStr, phase, nSiteInt) |> sanitize!
    end

    function PauliStr(list::AbstractVector{PauliSym}, phase::PhaseFactor=posRea)
        nSite = length(list) #> `0` => empty string => identity

        nSitePerWord = 8 * sizeof(UInt)
        nWord = cld(nSite, nSitePerWord)
        xStr = Memory{UInt}(undef, nWord); fill!(xStr, zero(UInt))
        zStr = Memory{UInt}(undef, nWord); fill!(zStr, zero(UInt))

        for i in 1:nSite
            ele = list[firstindex(list)+i-1]

            isZ, isX = if ele == symI
                false, false
            elseif ele == symZ
                true, false
            elseif ele == symX
                false,  true
            else #> symY
                true,  true
            end

            bitPos  = i - 1
            wordIdx = (bitPos ÷ nSitePerWord) + 1
            bitMask = one(UInt) << (bitPos % nSitePerWord)
            isX && (xStr[wordIdx] |= bitMask)
            isZ && (zStr[wordIdx] |= bitMask)
        end

        new(xStr, zStr, phase, nSite)
    end
end

function PauliStr(pStr::PauliStr, nSite::Integer=pStr.n, phase::PhaseFactor=pStr.phase)
    res = PauliStr(pStr.x, pStr.z, phase, nSite)
    #> An extension can expose padding bits in the last word copied from the source
    iWord = length(pStr.x)
    res.n > pStr.n && clearPaddingBits!(res, iWord, pStr.n, iWord)
    res
end


function Base.hash(pStr::PauliStr, hashCode::UInt)
    code = hash(pStr.phase, hashCode)
    code = hash(pStr.n, code)
    code = hash(pStr.x, code)
    hash(pStr.z, code)
end

function Base.:(==)(pStr1::PauliStr, pStr2::PauliStr)
    isequal(pStr1.phase, pStr2.phase) && 
    isequal(pStr1.n    , pStr2.n    ) && 
    isequal(pStr1.x    , pStr2.x    ) && 
    isequal(pStr1.z    , pStr2.z    )
end


"""
    Base.isless(a::PauliStr, b::PauliStr) -> Bool

Compare two [`PauliStr`](@ref) under a deterministic total order consistent with `==`, and 
return whether `a` orders strictly **before** `b`. Four attributes are compared in the 
following order based on their priorities (with the first mismatched attribute deciding 
the result):

1. Explicit site count: evaluated via [`countSites`](@ref), in ascending order.
2. Pauli weight: evaluated via [`countWeight`](@ref), in ascending order.
3. Operator content: comparison of the highest-indexed site where `a` and `b` carry 
   different single-site operators, which follows the value order of [`PauliSym`](@ref): 
   `symI`, `symZ`, `symX`, `symY`.
4. Phase: comparison of the Z₄ exponent of `.phase::`[`PhaseFactor`](@ref) such that all 
   possible phase values follow the order: `+1`, `+im`, `-1`, `-im`.

Every attribute is defined purely in terms of the operator content of each compared string 
regardless of the underlying storage buffers' word size (`8*sizeof(UInt)`). This order 
underlies the canonical term order of [`PauliSum`](@ref).

# Examples
```jldoctest
julia> pauli"II" < pauli"ZI" < pauli"XI" < pauli"IZ" < pauli"IX" < pauli"XX"
true

julia> pauli"X" < PhaseFactor(1) * pauli"X" < PhaseFactor(2) * pauli"X"
true
```
"""
function Base.isless(a::PauliStr, b::PauliStr)
    aSiteCount = countSites(a)
    bSiteCount = countSites(b)
    aSiteCount != bSiteCount && (return (aSiteCount < bSiteCount))

    aStrWeight = countWeight(a)
    bStrWeight = countWeight(b)
    aStrWeight != bStrWeight && (return (aStrWeight < bStrWeight))

    #> Direct comparison instead of `genPlainPauliStrKey` as the latter only pays off when 
    #> the keys are cached for many pair-wise comparisons (as in `sortPermStrings`)
    directOrderPauliStr(a, b)
end

function isPlainPauliStr(str::PauliStr)
    nWordInt = sizeof(Int)
    2nWordInt <= sizeof(UInt128) && countSites(str) <= 8nWordInt
end

#> Sort key of a bit-plain `PauliStr`. Calling `isless` with two such keys must return 
#> consistently with calling `isless` with their strings
function genPlainPauliStrKey(str::PauliStr)
    isPlainPauliStr(str) || throw(AssertionError("`str` is not a bit-plain `PauliStr`."))
    nWord = length(str.x)
    word = iszero(nWord) ? zero(UInt128) : interleaveBits(UInt128, str.x[], str.z[])
    (countSites(str), countWeight(str), word, UInt8(str.phase))
end

#> The exception of `checkSiteCountMatch`, built once instead of at the throw site. A call 
#> of `ArgumentError("...")` in the body of a function `f` (i.e., at the throw site) 
#> remains an evaluation after optimization and counts toward the inlining cost of `f` and 
#> of every outer function `f` is inlined into (even inside a `@boundscheck` block), which 
#> can make an outer function too costly to be inlined (as estimated by the compiler).
const CONSTVAR!!siteCountMismatchError = 
      ArgumentError("Two input `PauliStr` must have equal site counts (via `countSites`).")

function checkSiteCountMatch(a::PauliStr, b::PauliStr)
    countSites(a) == countSites(b) || throw(CONSTVAR!!siteCountMismatchError)
    nothing
end

#> Order of `a` and `b` with the same site count by their single-site operators from the 
#> highest site down, then by their phases. Pauli weights are not included for comparison. 
#> The equality of the site counts guards the unchecked word accesses below.
function directOrderPauliStr(a::PauliStr, b::PauliStr)::Bool #> `a` < `b` -> `true`
    checkSiteCountMatch(a, b)

    @inbounds for i in 1:length(a.x) #> By single-site operator (`I < Z < X < Y`)
        ax, bx = a.x[end-i+1], b.x[end-i+1]
        az, bz = a.z[end-i+1], b.z[end-i+1]
        bitsDiff = (ax ⊻ bx) | (az ⊻ bz)
        if !iszero(bitsDiff)
            mask = one(UInt) << (8sizeof(UInt) - leading_zeros(bitsDiff) - 1) #> ...0100...
            aCode = (!iszero(ax & mask), !iszero(az & mask)) #> nonzero -> non-identity op
            bCode = (!iszero(bx & mask), !iszero(bz & mask))
            return (aCode < bCode)
        end
    end

    UInt8(a.phase) < UInt8(b.phase) #> By phase (`posRea < posImg < negRea < negImg`)
end


"""
    pauli"..." -> PauliStr

    @pauli_str expr -> PauliStr

A custom string literal (and its underlying macro) that builds a [`PauliStr`](@ref). When
`@pauli_str` is directly invoked, any expression `expr` that evaluates (at runtime in the
invoking scope) to either one of the following two types of `input` is accepted:

- `input::AbstractString`: an optional phase marker followed by one Pauli character 
  (`'I'`, `'X'`, `'Y'`, or `'Z'`) per site. The subsequent evaluation is equivalent to 
  [`toPauliStr(input)`](@ref `toPauliStr(::AbstractString)`).
- `input::AbstractVector{<:Integer}` (only supported by `@pauli_str`): an integer vector 
  where the `k`-th element is effectively a two-bit code of [`PauliSym`](@ref) that 
  specifies the Pauli operator acting on site `k`. The subsequent evaluation is equivalent 
  to [`toPauliStr(input, PhaseFactor(0))`](@ref `toPauliStr`).

!!! info
    In both forms, the `k`-th Pauli character (or integer) of `input` specifies the 
    single-site Pauli operator acting on site `k`, and the resulting `PauliStr` spans 
    (verifiable via `countSites`) as many sites as the count of Pauli letters (or 
    integers). A phase marker alone (e.g., `pauli"-"`) therefore yields a zero-site string 
    carrying that phase.

# Examples
```jldoctest
julia> pauli"IZXY" == (@pauli_str [0, 1, 2, 3]) == @pauli_str([0, 1, 2, 3])
true

julia> let str="IX", lst=[0, 2]; (@pauli_str str) == (@pauli_str lst) end
true

julia> pauli"-iXXIX" == PhaseFactor(3) * pauli"XXIX"
true

julia> (@pauli_str toString(pauli"-XXIX", denseString=true)) == pauli"-XXIX"
true
```
"""
macro pauli_str(ex)
    quote
        let val=$(esc(ex))
            val isa AbstractString ? toPauliStr(val) : toPauliStr(val, posRea)
        end
    end
end


"""
    evalPhase(pStr::PauliStr) -> Complex{Int}

Evaluate the phase factor of `pStr`.
"""
evalPhase(pStr::PauliStr) = evalPhase(pStr.phase)


"""
    indexSite(str::PauliStr, i::Integer, indexImplicitSite::Bool=false) -> PauliSym

Return the single-site Pauli operator acting on site `i` of `str` as a 
[`PauliSym`](@ref). When `indexImplicitSite=false` (default), `i` must be in 
`1:`[`countSites(str)`](@ref `countSites`); when `indexImplicitSite=true`, any `i` beyond 
the explicit site count returns the implicit identity `symI`, hence `i` need only be 
positive. The phase of `str` (`str.phase`) does not affect the returned value.
"""
function indexSite(str::PauliStr, i::Integer, indexImplicitSite::Bool=false)
    iInt = toBitIntData(i, :i)
    nSite = countSites(str)
    if indexImplicitSite
        iInt < 1 && throw(DomainError(i, "`i` must be a positive integer."))
        iInt > nSite && (return symI)
    else
        1 <= iInt <= nSite || throw(DomainError(i, "`i` must be in 1:$nSite."))
    end
    nSitePerWord = 8 * sizeof(UInt)
    iWord, iBit = fldmod1(iInt, nSitePerWord)
    mask = one(UInt) << (iBit - 1)
    hasX = !iszero(str.x[begin+iWord-1] & mask)
    hasZ = !iszero(str.z[begin+iWord-1] & mask)
    PauliSym(2hasX + hasZ)
end


"""
    toString(pStr::PauliStr; denseString::Bool=false, omitPlusSign::Bool=denseString) -> 
    String

Return a `String` representation of `pStr::`[`PauliStr`](@ref). The returned `String` is 
prefixed by the marker of `pStr.phase`, represented by `"+"`, `"+i"`, `"-"`, or `"-i"`. 
When `omitPlusSign=true`, the character `'+'` is omitted. 

When `denseString=false` (the default sparse representation), identity sites are omitted 
and each non-identity Pauli character carries its (1-based) site index as a subscript 
(e.g., `"+X₁X₂X₄"`). The body (excluding the phase prefix) also collapses to `"I"` whenever 
every site carries the identity (including the zero-site case). 

When `denseString=true` (the dense representation), every site in `1:pStr.n` emits one 
character (`'I'`, `'X'`, `'Y'`, or `'Z'`). In this format, the returned value can be 
accepted by [`@pauli_str`](@ref) as a string literal.

!!! info
    When `pStr` is a zero-site string, the body of the returned string (after the phase 
    prefix) is `"I"`, so parsing it back with `@pauli_str` yields a single-site identity 
    rather than a zero-site string:
    ```jldoctest
    julia> countSites(@pauli_str toString(pauli"-", denseString=true)) == 1
    true
    ```

# Examples
```jldoctest
julia> toString(pauli"XXIX")
"+X₁X₂X₄"

julia> toString(pauli"XXIX", denseString=true)
"XXIX"

julia> toString(pauli"-iXXIX", denseString=true)
"-iXXIX"

julia> let s = pauli"-XXIX"; (@pauli_str toString(s, denseString=true)) == s end
true
```
"""
function toString(pStr::PauliStr; denseString::Bool=false, omitPlusSign::Bool=denseString)
    buffer = IOBuffer()

    for i in 1:pStr.n
        print(buffer, toString(pStr, i; denseString))
    end

    body = String(take!(buffer))
    isempty(body) && (body = "I")
    toString(pStr.phase; omitPlusSign) * body
end

"""
    toString(pStr::PauliStr, i::Integer; denseString::Bool=false) -> String

Return the `String` representation of the single-site Pauli operator acting on site `i` of 
`pStr::`[`PauliStr`](@ref), i.e., the portion of `toString(pStr; denseString)` that site 
`i` contributes to the string body (except for an all-identity string which collapses to 
`"I"`). The phase of `pStr` (`pStr.phase`) does not affect the returned value. `i` must be 
in `1:`[`countSites(pStr)`](@ref `countSites`).
"""
function toString(pStr::PauliStr, i::Integer; denseString::Bool=false)
    iInt = toBitIntData(i, :i)
    sym = indexSite(pStr, iInt)

    if sym == symI
        denseString ? string(CONSTVAR!!pauliChars[begin]) : ""
    else
        char = CONSTVAR!!pauliChars[begin + Int(sym)]
        char * (denseString ? "" : getSubscriptStr(iInt))
    end
end

const CONSTVAR!!maximalFullShowSize = 20
const CONSTVAR!!minimalKeptShowSize = CONSTVAR!!maximalFullShowSize - 2
@assert CONSTVAR!!maximalFullShowSize > CONSTVAR!!minimalKeptShowSize > 1
@assert iseven(CONSTVAR!!minimalKeptShowSize)

"""
    Base.show(io::IO, op::PauliStr) -> Nothing

Print the output `String` from [`toString(op::PauliStr)`](@ref `toString`) to `io`. When 
`io` carries the `IOContext` property `:limit=>true` (i.e., `true === get(io, :limit, 
false)`), e.g., the REPL's default display buffer, and 
[`countWeight(op)`](@ref `countWeight`)` > $CONSTVAR!!maximalFullShowSize`, only the first 
and last $(CONSTVAR!!minimalKeptShowSize÷2) non-identity single-site operators are printed, 
with the omitted operators replaced by `" … "`. Otherwise, the complete string is always 
printed (in the default format).
"""
function Base.show(io::IO, op::PauliStr)
    if get(io, :limit, false) === true && countWeight(op) > CONSTVAR!!maximalFullShowSize
        print(io, toString(op.phase))

        edgeOpNum = CONSTVAR!!minimalKeptShowSize ÷ 2
        nSite = countSites(op)
        printCounter = 0

        #> Leading block: the first `edgeOpNum` non-identity single-site operators
        i = 0
        while printCounter < edgeOpNum
            str = toString(op, (i += 1))
            isempty(str) ? continue : print(io, str)
            printCounter += 1
        end

        print(io, " … ")

        #> Trailing block: locate its first site by a backward scan, then print forward
        j = nSite + 1
        while printCounter > 0
            indexSite(op, (j -= 1)) == symI || (printCounter -= 1)
        end
        for idx in j:nSite
            str = toString(op, idx)
            isempty(str) || print(io, str)
        end
    else
        print(io, toString(op))
    end

    nothing
end

"""
    Base.show(io::IO, ::MIME"text/plain", op::PauliStr) -> Nothing

Print the rich display of `op::`[`PauliStr`](@ref) to `io`: the printed output of 
`show(io, op)`, followed by the annotation `"  (\$n sites)"` with 
`n=`[`countSites(op)`](@ref `countSites`), whenever `n > 1`. When `io` carries the 
`IOContext` property `:compact=>true`, the annotation is omitted and the display output 
falls back to `show(io, op)`.
"""
function Base.show(io::IO, ::MIME"text/plain", op::PauliStr)
    show(io, op)
    if get(io, :compact, false) !== true
        nSite = countSites(op)
        nSite > 1 && print(io, "  ($nSite sites)")
    end
    nothing
end


"""
    PauliTermDict{T<:SignedReal} <: AbstractDict{PauliStr, NTuple{ 2, Complex{T} }}

A Pauli-term dictionary (aliasing `Base.Dict`) whose keys are `PauliStr`. For each key 
`pStr`, the stored value is a `coeffPair::NTuple{2, Complex{T}}`, in which the first 
element is the naive (summed) value of a coefficient associated with `pStr`, and the second 
element is the accumulated residue.
"""
const PauliTermDict{T<:SignedReal} = NeuAccumulator{PauliStr, Complex{T}}


const PauliTerm{T<:SignedReal} = Pair{PauliStr, Complex{T}}


"""
    PauliSum{T<:SignedReal}

A linear combination of Pauli strings, i.e., a general operator

```math
\\sum_k c_k \\, \\hat{P}_k,
```
where ``c_k \\, \\hat{P}_k`` is the ``k``-th Pauli term expressed as the scalar 
multiplication between Pauli string ``\\hat{P}_k`` and its associated coefficient ``c_k``. 
All the Pauli terms in a `PauliSum` are stored as two parallel buffers: ``\\hat{P}_k`` in 
`.str::Memory{PauliStr}` and ``c_k`` in `.coeff::Memory{Complex{T}}` for all possible 
values of integer ``k`` (``k \\geq 1``).

# Properties
- `.str::Memory{PauliStr}`: the Pauli strings, one per stored term.
- `.coeff::Memory{Complex{T}}`: the coefficients associated with the Pauli strings, with 
  `length(.coeff) == length(.str)`.

# Equality
The operator `==` compares the stored strings (`.str`) and corresponding coefficients 
(`.coeff`) of two `PauliSum` in order. For dictionary keys, `isequal` additionally 
distinguishes signed zeros and treats corresponding NaNs as equal.

!!! info
    For any binary operation that combines two `PauliSum` (or one `PauliStr` and one 
    `PauliSum`) explicitly acting on different numbers of sites, if algebraically it can 
    be distributed into the corresponding binary operation acting on two underlying 
    `PauliStr` (e.g., [`$(mul|>repr)`](@ref), [`checkCommute`](@ref)), it follows the same 
    implicit identity-padding convention for [`PauliStr`](@ref).

≡≡≡ Constructors ≡≡≡

    PauliSum(::Type{T}, strs::AbstractVector{PauliStr}, 
             coeffs::Union{AbstractVector{C}, C}, simplification::Bool=true
             ) where {T<:SignedReal, R<:SignedReal, C<:Union{Complex{R}, R}} -> 
    PauliSum{T}

    PauliSum(strs::AbstractVector{PauliStr}, coeffs::Union{AbstractVector{C}, C}, 
             simplification::Bool=true) where {T<:SignedReal, C<:Union{Complex{T}, T}} -> 
    PauliSum{T}

Construct a `res::PauliSum{T}` from `strs` and `coeffs`, where `T=real(C)` in the second 
signature. When `coeffs` is an `AbstractVector`, it must have the same length as `strs`, 
and each `coeffs[i]` is the coefficient initially associated with `strs[i]`; when `coeffs` 
is a `C` (scalar), it is the coefficient initially associated with every string in `strs`. 
The core data type `T` is restricted to [`SignedReal`](@ref) (which excludes `Bool`, 
`Unsigned`, and `Rational{<:Unsigned}`) because phase absorption must be able to scale a 
coefficient by `1`, `im`, `-1` or `-im`.

The strings are deep-copied and rebuilt at the maximum site count over `strs`, so every 
site added to a shorter string carries the identity. Every string stored in `res` therefore 
explicitly acts on the same number of sites (equal to 
[`countSites(res)`](@ref `countSites`)). Each string's phase is absorbed into its matching 
coefficient, so even with a `coeffs::C`, the stored coefficients may differ term by term.

# Pauli-term merging
Pauli strings that become equal after they are rebuilt and have their phases absorbed are 
merged to form a single term. Specifically, the term's coefficient is accumulated from the 
phase-included coefficients associated with all these effectively equal strings. The
accumulation uses complex coefficients with component type `promote_type(T, real(C))`
when `T` and `real(C)` are both exact or both floating-point, and `real(C)` otherwise.
Floating-point accumulation uses 
[Neumaier summation](https://doi.org/10.1002/zamm.19740540106). When accumulating in
`Complex{BigFloat}`, each component is rounded to the working precision before addition.
Exact accumulation uses checked addition. The result is then converted to `Complex{T}`.
A rational coefficient component converted to `BigFloat` is rounded once from its exact 
value. A term that needs no merging retains its stored precision, subject to phase 
absorption and type conversion. Within each sub-multiset of equal strings, coefficient 
values determine the accumulation order. Thus, the constructed `res` depends only on the 
multiset of input terms, regardless of their positions in `coeffs`. Finally, the Pauli 
terms in a constructed `PauliSum` are stored (and indexed) in strictly ascending order of 
their strings (by `isless(::PauliStr, ::PauliStr)`).

# Canonical form and simplified form
A `PauliSum` is in the **canonical form** if its strings share a common site count, carry 
the trivial phase `PhaseFactor(0)` and occur in strictly ascending order under `isless`. 
The **simplified form** additionally requires every coefficient to be nonzero. These first 
two constructors return the canonical form. With `simplification=true` (by default), they 
also remove terms whose coefficients are zero after merging and conversion to `Complex{T}`, 
yielding the simplified form. With `simplification=false`, such terms are retained.

A `PauliSum` is **sanitized** if every string it stores is sanitized. This storage 
property is independent of the canonical form. All `PauliSum` constructors return 
sanitized sums. On success, [`canonicalize!`](@ref) sanitizes the sum and restores its 
canonical form.

!!! note "Overflow checking policy for coefficients of exact numeric types"
    Phase absorption and term merging check for overflow when the accumulation type (during 
    the Neumaier summation) is based on fixed-width signed integers (e.g., `Int8`), even if 
    the core data type `T` of `PauliSum{T}` is a floating-point numeric type. After the 
    phase absorption and term merging, the coefficients are then converted to `Complex{T}`.

```
PauliSum(::Type{T}, strs::AbstractVector{PauliStr}=PauliStr[], 
         simplification::Bool=true) where {T<:SignedReal} -> 
PauliSum{T}
```

Construct a `PauliSum` with the coefficient of every Pauli string initialized to 
`one(Complex{T})`, i.e., shorthand for `PauliSum(strs, one(Complex{T}), simplification)`. 
`T` is subject to the same restriction as in the first initialization method.

    PauliSum(::Type{T}, h::PauliSum, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

    PauliSum(h::PauliSum{T}, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

Rebuild `h` as a new `PauliSum{T}` with freshly allocated buffers that do not reference the 
data in `h`. These constructors restore the canonical form and, when `simplification=true`, 
the simplified form.

When `T` is specified, the coefficients are converted to `Complex{T}`. An inexact 
conversion to an integer throws an `InexactError`. Conversion to a narrower floating-point 
type may round a coefficient to zero, in which case the term is dropped when 
`simplification=true`. The same restrictions on `T` apply as in the first constructor.

    PauliSum(f::F, ::Type{T}, h::PauliSum{S}, simplification::Bool=true
             ) where {F<:$AbstractCallable, T<:SignedReal, S<:SignedReal} -> 
    PauliSum{T}

Build a `PauliSum{T}` from terms generated by `h.str[i] => f(h.coeff[i])` for all possible 
`i`. Specifically, each return value of `f` is converted to `Complex{T}` before phase 
absorption and term merging, which also take place in `Complex{T}`. A rational coefficient 
component converted to `BigFloat` is rounded once from its exact value. 

The argument `simplification` applies the same rule as in the first constructor to 
determine the final form of the constructed `PauliSum{T}`. The result does not reference 
any data in `h`, and each stored string is an independent copy.

In particular, `PauliSum(identity, T, h)` can behave differently from `PauliSum(T, h)` when 
conversion and promotion are involved. For example, if `h` consists of two copies of the 
same string with trivial phases and coefficients `0.5`, the former throws an `InexactError` 
for `T = Int`, while the latter returns a single-term `PauliSum{T}` with coefficient `1`.

```jldoctest
julia> h = PauliSum([pauli"X", pauli"Z"], [1 + 2im, 3]);

julia> PauliSum(real, Float32, h) == PauliSum([pauli"X", pauli"Z"], Float32[1, 3])
true
```

    PauliSum(selector::F, h::PauliSum{T}, checkForm::Bool=true
             ) where {F<:$AbstractCallable, T<:SignedReal} -> 
    PauliSum{T}

Low-level constructor that builds a `PauliSum` from the subset of `h`'s terms picked out 
by a callable object `selector`, which must have the following method signature:

    selector(term::Pair{PauliStr, Complex{T}}) where {T<:SignedReal} -> Bool

where `term.first` directly refers to a `PauliStr` stored in `h` (i.e., no data copying). 
By iterating through all the terms in `PauliSum`, `selector` is used to retain all the 
terms (when input as a `Pair`) for which it returns `true`. This constructor respects the 
term order of `h` and performs no phase absorption, merging, or re-sorting. Consequently, 
if `h` is in the canonical form (or the simplified form), so is the result, as a 
subsequence formed by the retained strings remains strictly ascending. With either value 
of `checkForm`, an unsanitized string in `h` raises an `ArgumentError` before the first 
call to `selector`. By default (`checkForm=true`), `h` must also be in the canonical 
form (see [`isCanonical`](@ref)).

!!! warning
    Unlike other constructor methods, the retained strings are NOT reconstructed 
    (deep-copied). In other words, the entries in the field `.str` of the returned 
    `res::PauliSum` by this constructor are the same (subset of) `PauliStr` held by 
    `h.str`. With either value of `checkForm`, if any retained string is unsanitized after 
    selection, the constructor still throws an `ArgumentError`. To obtain a canonical-form 
    `PauliSum` independent from `h`, rebuild the filtered result via 
    `PauliSum(res, simplification)`.
"""
struct PauliSum{T<:SignedReal} <: DiscreteOperator
    str::Memory{PauliStr}
    coeff::Memory{Complex{T}}

    function PauliSum(f::F, ::Type{T}, h::PauliSum{S}, simplification::Bool=true
                      ) where {F<:AbstractCallable, T<:SignedReal, S<:SignedReal}
        checkCoreDataTypeForPauliSum(T)
        nStr = countStrings(h)
        strs = map(PauliStr, h.str)
        coeffs = Memory{Complex{T}}(undef, nStr)

        #> The PauliStr constructor has already sanitized each private copy
        if !isCanonical(new{S}(strs, h.coeff); checkSanitization=false)
            for (i, c) in enumerate(h.coeff)
                coeffs[begin+i-1] = accurateConvert(Complex{T}, f(c))
            end
            return PauliSum(T, strs, coeffs, simplification)
        end

        #> Strings in a canonical `new{S}(strs, h.coeff)` need no merging or sorting
        k = 0
        for (s, c) in zip(strs, h.coeff)
            val = (canonicalizeNaN∘accurateConvert)(Complex{T}, f(c))
            simplification && iszero(val) && continue
            k += 1
            strs[begin+k-1] = s
            coeffs[begin+k-1] = val
        end
        k == nStr && (return new{T}(strs, coeffs))
        new{T}(strs[begin:begin+k-1], coeffs[begin:begin+k-1])
    end

    function PauliSum(selector::F, h::PauliSum{T}, checkForm::Bool=true
                      ) where {F<:AbstractCallable, T<:SignedReal}
        checkPauliOpForm(h, checkForm; requireSanitized=true)

        s = h.str
        c = h.coeff
        flags = Memory{Bool}(undef, length(s))
        nKept = 0
        #> Both fixed-size buffers have the same length. Keep selector checks enabled.
        for j in 1:length(s)
            @inbounds term = s[begin+j-1] => c[begin+j-1]
            keep = selector(term)::Bool
            @inbounds flags[begin+j-1] = keep
            nKept += keep
        end

        #> A later selector call can invalidate an earlier retained string
        sKept = Memory{PauliStr}(undef, nKept)
        cKept = Memory{Complex{T}}(undef, nKept)
        iszero(nKept) && (return new{T}(sKept, cKept))

        i = 0
        #> Each true flag accounts for one slot in each output buffer.
        @inbounds for (j, keep) in enumerate(flags)
            keep || continue
            i += 1
            str = s[begin+j-1]
            if !isSanitized(str)
                throw(ArgumentError("String $j in `h` is unsanitized after selection."))
            end
            sKept[begin+i-1] = str
            cKept[begin+i-1] = c[begin+j-1]
        end

        new{T}(sKept, cKept)
    end

    function PauliSum(::Type{T}, strs::AbstractVector{PauliStr}, 
                      coeffs::Union{AbstractVector{C}, C}, 
                      simplification::Bool=true) where {T<:SignedReal, C<:SRealOrComplex}
        inputSize = length(strs)
        checkCoreDataTypeForPauliSum(T)
        if (coeffs isa AbstractVector) && inputSize != length(coeffs)
            throw(ArgumentError("`strs` and `coeffs` should have the same length."))
        end

        sBuffer = Memory{PauliStr}(undef, inputSize)

        if iszero(inputSize)
            sRes = sBuffer
            cRes = Memory{Complex{T}}(undef, inputSize)
        else
            nSite = maximum(countSites, strs)
            for i in 1:inputSize; sBuffer[begin+i-1] = PauliStr(strs[begin+i-1], nSite) end
            extC = extendType(T, complex(C)) #> Choose the accumulation type
            cBuffer = Memory{extC}(undef, inputSize)
            dumpTo!(cBuffer, coeffs)

            #> Canonical order of the terms, which also fixes the accumulation order
            absorbPhases!(sBuffer, cBuffer, false)
            #>> Only sort terms if they are not already sorted
            checkPauliTermOrder(sBuffer, cBuffer) || sortStrings!(sBuffer, cBuffer, true)

            k = 1
            mergedSize = 0
            @inbounds while k <= inputSize #>> Each run of equal strings starts from `k`
                str = sBuffer[begin+k-1]
                acc = cBuffer[begin+k-1]
                accResidue = zero(acc)

                k += 1
                while k <= inputSize && sBuffer[begin+k-1] == str
                    val = cBuffer[begin+k-1]
                    acc, accResidue = neumaierAdd(acc, val, accResidue)
                    k += 1
                end

                coeff = finishNeumaierSum(acc, accResidue)

                #> Terms with zero coefficients are dropped only when `simplification=true`
                if !(simplification && (iszero∘accurateConvert)(Complex{T}, coeff))
                    mergedSize += 1
                    sBuffer[begin+mergedSize-1] = str
                    cBuffer[begin+mergedSize-1] = coeff
                end
            end

            noMerging = (mergedSize == inputSize) #>> `true`: No duplicates or dropped terms

            if noMerging
                sRes = sBuffer
            else
                sRes = Memory{PauliStr}(undef, mergedSize)
                copyto!(sRes, firstindex(sRes), sBuffer, firstindex(sBuffer), mergedSize)
            end

            if noMerging && extC === Complex{T}
                cRes = cBuffer
            else
                cRes = Memory{Complex{T}}(undef, mergedSize)
                @inbounds for i in 1:mergedSize
                    #> The summed-over coefficients need to be converted to `Complex{T}`
                    cRes[begin+i-1] = accurateConvert(Complex{T}, cBuffer[begin+i-1])
                end
            end
        end

        new{T}(sRes, cRes)
    end
end

function checkCoreDataTypeForPauliSum(::Type{T}, typeName::Symbol=:T) where {T}
    if !(isconcretetype(T) && (T <: SignedReal))
        throw(ArgumentError("`$typeName = $T` is not a valid core data type: it must be a "*
                            "concrete subtype of $SignedReal."))
    end

    nothing
end

#> Generate a multi-component key of the coefficient associated with a Pauli term in a 
#> comparison for sorting. `evalMagnitude` is the hardware-agnostic replacement for `abs`.
genCoeffCompKey(coeff::SRealOrComplex) = (evalMagnitude(coeff), real(coeff), imag(coeff))

#> Check whether the terms `(strs[i], coeffs[i])` are already in the order established by 
#> `sortStrings!(strs, coeffs, true)`.
function checkPauliTermOrder(strs::AbstractVector{PauliStr}, 
                             coeffs::AbstractVector{<:SRealOrComplex})
    nTerm = length(strs)
    if nTerm != length(coeffs)
        throw(ArgumentError("`strs` and `coeffs` should have the same length."))
    end

    @inbounds for i in 2:nTerm
        strPrev = strs[begin+i-2]
        strHere = strs[begin+i-1]
        isless(strHere, strPrev) && (return false)
        if strPrev == strHere
            keyPrev = genCoeffCompKey(coeffs[begin+i-2])
            keyHere = genCoeffCompKey(coeffs[begin+i-1])
            isless(keyHere, keyPrev) && (return false)
        end
    end

    true
end

function PauliSum(strs::AbstractVector{PauliStr}, coeffs::Union{AbstractVector{C}, C}, 
                  simplification::Bool=true) where {C<:SRealOrComplex}
    PauliSum(real(C), strs, coeffs, simplification)
end

function PauliSum(::Type{T}, strs::AbstractVector{PauliStr}=PauliStr[], 
                  simplification::Bool=true) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T) #> First ensure that `T` is a valid core data type
    PauliSum(strs, one(Complex{T}), simplification)
end

function PauliSum(::Type{T}, h::PauliSum, simplification::Bool=true) where {T<:SignedReal}
    PauliSum(T, h.str, h.coeff, simplification)
end

function PauliSum(h::PauliSum{T}, simplification::Bool=true
                  )::PauliSum{T} where {T<:SignedReal}
    PauliSum(T, h, simplification)
end

function Base.hash(pSum::PauliSum, hashCode::UInt)
    code = hash(pSum.str, hashCode)
    hash(pSum.coeff, code)
end

#> Compare coefficients first. For matching types, retain the native buffer comparison.
#> For mixed types, `BigFloat == Rational` can round at the current working precision.
function Base.:(==)(s1::PauliSum{T}, s2::PauliSum{S}) where {T<:SignedReal, S<:SignedReal}
    T === S && (return (s1.coeff == s2.coeff && s1.str == s2.str))
    countStrings(s1) == countStrings(s2) || (return false)

    for (x, y) in zip(s1.coeff, s2.coeff)
        checkEqual(real(x), real(y)) && checkEqual(imag(x), imag(y)) || (return false)
    end

    s1.str == s2.str
end

function Base.isequal(s1::PauliSum{T}, s2::PauliSum{S}) where {T<:SignedReal, S<:SignedReal}
    T === S && (return isequal(s1.coeff, s2.coeff) && s1.str == s2.str)
    countStrings(s1) == countStrings(s2) || (return false)

    function isSame(x, y)
        if isnan(x)
            isnan(y)
        else
            checkEqual(x, y) && (!iszero(x) || ( signbit(x) == signbit(y) ))
        end
    end

    for (x, y) in zip(s1.coeff, s2.coeff)
        isSame(real(x), real(y)) && isSame(imag(x), imag(y)) || (return false)
    end

    s1.str == s2.str
end


#> Internal method for constructing `PauliSum` from `PauliTermDict`
function combinePauliTerms!(termDict::PauliTermDict{T}) where {T<:SignedReal}
    nTermMax = length(termDict)
    pStrs = sizehint!(PauliStr[], nTermMax)
    coeffs = sizehint!(Complex{T}[], nTermMax)

    for (str, pair) in termDict
        coeff = finishNeumaierSum(pair...)
        iszero(coeff) && continue
        push!(pStrs, str)
        push!(coeffs, coeff)
    end

    res = PauliSum(pStrs, coeffs) #> Keys that differ only by their phases are merged here
    empty!(termDict)
    res
end


const PauliStrOrSum = Union{PauliStr, PauliSum}

getCoreDataType(::Type{PauliSum{T}}) where {T<:SignedReal} = T
getCoreDataType(::Type{<:PauliSum}) = SignedReal
getCoreDataType(::Type{PauliStr}) = Int
#> `PauliStr` does not affect the promotion of core data types on the path of `PauliSum`
getCoreDataType(T::Type{<:PauliStrOrSum}) = getCoreDataType(typeintersect(T, PauliSum))


"""
    indexTerm(h::PauliSum{T}, i::Integer, copyStr::Bool=true) where {T<:SignedReal} -> 
    Pair{PauliStr, Complex{T}}

Return the `i`-th term of `h` as `res::Pair`. Specifically, `res.first` corresponds to 
`h.str[begin+i-1]`. When `copyStr=true` (by default), `res.first` is a fresh copy holding 
no reference to the data in `h`; when `copyStr=false`, `res.first===h.str[begin+i-1]`, 
which can be used to avoid copying. Additionally, `res.second` corresponds to the 
coefficient associated with the `i`-th term. `i` must be in `1:length(h.str)`.

!!! warning
    When `copyStr=false`, mutating `res.first` modifies `h` in place, after which `h` may 
    no longer be in the canonical form.
"""
function indexTerm(h::PauliSum, i::Integer, copyStr::Bool=true)
    iInt = toBitIntData(i, :i)
    nTerm = length(h.str)
    1 <= iInt <= nTerm || throw(DomainError(i, "`i` must be in 1:$nTerm."))
    str = h.str[begin+iInt-1]
    (copyStr ? PauliStr(str) : str) => h.coeff[begin+iInt-1]
end


"""
    setCoeff!(h::PauliSum{T}, coeff::Union{R, Complex{R}}, i::Integer, 
              copyStr::Bool=true) where {T<:SignedReal, R<:SignedReal} -> 
    Pair{PauliStr, Complex{T}}

Overwrite the coefficient of the `i`-th term of `h` with `coeff` converted to 
`Complex{T}` (an `InexactError` is thrown if the conversion fails), then return the 
updated term `res::Pair{PauliStr, Complex{T}}`. Same as for [`indexTerm`](@ref), `i` must 
be in `1:length(h.str)`, and the optional argument `copyStr` controls whether `res.first` 
is a copy of `h.str[begin+i-1]`.

!!! warning
    `setCoeff!` does not remove the `i`-th term even when `coeff` is exactly zero. 
    Therefore, the mutated `h` might no longer be in the simplified form even if it was 
    before, whereas its canonical form would still remain, as the latter does not depend on 
    the term coefficients (see [`isCanonical`](@ref)). To obtain a `PauliSum` without 
    zero-coefficient terms, rebuild the mutated `h` via `PauliSum(h, true)`.
"""
function setCoeff!(h::PauliSum, coeff::SRealOrComplex, i::Integer, copyStr::Bool=true)
    iInt = toBitIntData(i, :i)
    nTerm = length(h.str)
    1 <= iInt <= nTerm || throw(DomainError(i, "`i` must be in 1:$nTerm."))
    h.coeff[begin+iInt-1] = accurateConvert(eltype(h.coeff), coeff)
    indexTerm(h, iInt, copyStr)
end


"""
    listTerms(h::PauliSum{T}, copyStr::Bool=true) where {T<:SignedReal} -> 
    Vector{Pair{ PauliStr, Complex{T} }}

Return all terms of `h` as a `Vector` of `Pair`s in the canonical term order, where the 
`i`-th element equals [`indexTerm(h, i, copyStr)`](@ref `indexTerm`). When `copyStr=true` 
(by default), the returned strings hold no reference to the data in `h`.

!!! warning
    When `copyStr=false`, mutating any returned string modifies `h` in place, after which 
    `h` may no longer be in the canonical form.
"""
function listTerms(h::PauliSum, copyStr::Bool=true)
    map(h.str, h.coeff) do str, coeff
        (copyStr ? PauliStr(str) : str) => coeff
    end
end


"""
    dissectTerms(finalizer::F, ::Type{C}, 
                 terms::AbstractVector{<:Union{PauliStr, PauliSum}}, 
                 passStoredStr::Bool=false
                 ) where {F<:Union{Function, Type}, C<:Complex{<:SignedReal}} -> 
    Pair{Memory{PauliStr}, Memory{C}}

Dissect `terms` into two new buffers and return `strs => coeffs`, where `coeffs[i]` is the 
coefficient associated with `strs[i]`. Each bare [`PauliStr`](@ref) contributes one string 
with initial coefficient `one(C)`. Each [`PauliSum`](@ref) contributes its 
strings and coefficients in stored order. The buffers preserve the order of `terms`, 
including repeated strings and terms with zero coefficients.

For each term, this function stores the string `s` in `strs` and the value of 
`finalizer(s => c)` converted to `C` in `coeffs`. The choice of `s` and `c` depends on 
`passStoredStr`:
- With `passStoredStr=false` (default), `s` is a fresh copy of the input string with 
  its phase reset to unity. The coefficient `c` includes the phase of the input string.
  Phase absorption uses the original coefficient type before `finalizer` is called.
- With `passStoredStr=true`, `s` is the input string with its phase intact, and `c` is 
  the original coefficient.

The call `dissectTerms(Base.last, C, terms, true)` converts each coefficient to `C` and 
leaves phase absorption and the merging of repeated strings to the `PauliSum` constructor.

!!! warning
    With `passStoredStr=true`, mutating a string in `finalizer` or through `strs` also 
    mutates the corresponding string in `terms`.

# Examples
```jldoctest
julia> s = pauli"iZ";

julia> strs, coeffs = Paulimorphic.dissectTerms(last, Complex{Int}, [s]);

julia> only(strs) == pauli"Z" && only(coeffs) == im
true

julia> strs, coeffs = Paulimorphic.dissectTerms(last, Complex{Int}, [s], true);

julia> only(strs) === s && only(coeffs) == 1
true
```
"""
function dissectTerms(finalizer::F, ::Type{C}, terms::AbstractVector{<:PauliStrOrSum}, 
                      passStoredStr::Bool=false) where 
                     {F<:AbstractCallable, C<:Complex{<:SignedReal}}
    nStr = mapreduce(countStrings, +, terms, init=0)
    strs = Memory{PauliStr}(undef, nStr)
    coeffs = Memory{C}(undef, nStr)

    unitIdx = 0
    i = 1
    for term in terms #> No `@inbounds` as `terms` might change during the iteration
        if finalizer isa typeof(Base.last) && passStoredStr && term isa PauliStr
            #> Keep the phase on the stored string and assign a unit coefficient
            strs[begin+i-1] = term
            #>> Reuse the unit coefficient of the first bare PauliStr
            if iszero(unitIdx)
                unitIdx = i
                coeffs[begin+i-1] = one(C)
            else
                coeffs[begin+i-1] = coeffs[begin+unitIdx-1]
            end
            i += 1
        else
            i = fillPauliTerms!(finalizer, strs, coeffs, i, term, passStoredStr)
        end
    end

    strs => coeffs
end

function fillPauliTerms!(finalizer::F, strs::AbstractVector{PauliStr}, 
                         coeffs::AbstractVector{C}, i::Int, term::PauliStrOrSum, 
                         passStoredStr::Bool
                         ) where {F<:AbstractCallable, C<:Complex{<:SignedReal}}
    if length(strs) != length(coeffs)
        throw(ArgumentError("`strs` and `coeffs` should have the same length."))
    end

    scope = term isa PauliStr ? (term=>one(C),) : zip(term.str, term.coeff)
    for (s, c) in scope
        sLocal, cLocal = finalizePauliTerm(finalizer, C, s=>c, passStoredStr)
        strs[begin+i-1] = sLocal
        coeffs[begin+i-1] = cLocal
        i += 1
    end

    i
end

function finalizePauliTerm(finalizer::F, ::Type{C}, 
                           term::Pair{PauliStr, <:Complex{<:SignedReal}}, 
                           passStoredStr::Bool
                           ) where {F<:AbstractCallable, C<:Complex{<:SignedReal}}
    s, c = term
    sLocal = passStoredStr ? s : PauliStr(s)
    cLocal = passStoredStr ? c : transferPhase!(sLocal, c).second
    sLocal => accurateConvert(C, finalizer(sLocal => cLocal))
end


"""
    countStrings(op::PauliStr) -> Int

    countStrings(op::PauliSum) -> Int

Return the number of Pauli strings directly stored in `op`. For `op::PauliStr`, `1` is 
always returned. For `op::PauliSum`, which stores exactly one string per term, the shared 
length of `op.str` and `op.coeff` is returned; specifically, every stored string is 
counted regardless of whether they are all distinct or any of them has a zero 
coefficient. When `op::PauliSum` holds no terms, `0` is returned.
"""
countStrings(::PauliStr) = 1

countStrings(op::PauliSum) = length(op.str)


"""
    countSites(str::PauliStr) -> Int

Return the number of sites `str` explicitly acts on (stored in its field `.n`). Per the 
implicit identity-padding convention (see [`PauliStr`](@ref)), `str` acts as the identity 
on every site beyond this count. Therefore, the returned value effectively describes the 
number of single-site operators required to represent `str` without implicit identity 
padding.
"""
countSites(str::PauliStr) = str.n

"""
    countSites(h::PauliSum) -> Int

Return the overall site count of `h`, i.e., the maximum site count over its Pauli 
strings. Therefore, this method does not require each string in `h.str` to explicitly 
act on the same number of sites. When `h` holds no terms, `0` is returned.
"""
function countSites(h::PauliSum)
    isempty(h.str) ? 0 : maximum(countSites, h.str)
end


"""
    countWeight(str::PauliStr) -> Int

Return the Pauli weight of `str`, i.e., the number of sites on which `str` acts as a 
non-identity single-site Pauli operator.
"""
function countWeight(str::PauliStr)
    weight = zero(Int)

    @inbounds @simd for i in 1:length(str.x)
        weight += count_ones(str.x[begin+i-1] | str.z[begin+i-1])
    end

    weight
end


"""
    absorbPhases!(strs::AbstractVector{PauliStr}, storage::AbstractVector{C},
                  deferPhaseReset::Bool=true) where {C<:Complex{<:SignedReal}} -> Nothing

Absorb each phase in `strs` into the corresponding coefficient in `storage` and reset the 
phase to `PhaseFactor(0)`. `storage` must have the same length as `strs`, and the entries 
of `storage` must be independently writable. A `SubArray` that references same parent-array 
entries repeatedly raises an `ArgumentError` before either input changes. Each `BigFloat` 
component retains its stored precision.

When `deferPhaseReset=true` (by default), phases are reset after all coefficients have been 
updated. If several entries in `strs` refer to the same `PauliStr`, each coefficient 
absorbs the original phase of the corresponding `PauliStr` entry. If an exact coefficient 
overflows, neither vector input is mutated. When `deferPhaseReset=false`, each phase is 
reset immediately after the corresponding coefficient is updated. Only the first occurrence 
of a shared `PauliStr` supplies its original phase. If an exact coefficient overflows, 
only earlier updates are retained and the remaining entries are left untouched.
"""
function absorbPhases!(strs::AbstractVector{PauliStr}, storage::AbstractVector{C},
                       deferPhaseReset::Bool=true) where {C<:Complex{<:SignedReal}}
    if length(strs) != length(storage)
        throw(ArgumentError("`strs` and `storage` should have the same length."))
    end

    #> Two writes to one slot would invalidate the overflow check on its original value
    if storage isa SubArray
        for idx in parentindices(storage)
            if idx isa AbstractArray && !checkUniqueIndices(idx)
                throw(ArgumentError("`storage` must have independently writable entries."))
            end
        end
    end

    if deferPhaseReset
        #> Check for nontrivial phases and validate exact coefficients in the same pass.
        #> Otherwise, overflow could leave a phase on both the string and its coefficient.
        needsUpdate = false
        for (i, str) in enumerate(strs)
            phase = str.phase
            phase == posRea && continue
            needsUpdate = true
            if !(C <: FloatOrComplex)
                applyPhase(storage[begin+i-1], phase) #> Overflow checking
            end
        end
        needsUpdate || (return nothing)
    end

    for (i, str) in enumerate(strs)
        phase = str.phase
        phase == posRea && continue
        storage[begin+i-1] = applyPhase(storage[begin+i-1], phase)
        deferPhaseReset || (str.phase = posRea) #> Immediately reset phase
    end

    #> Only reset the phase after all coefficients have been updated
    if deferPhaseReset
        for str in strs
            str.phase == posRea || (str.phase = posRea)
        end
    end

    nothing
end


function applyPhase(coeff::Complex{T}, phase::PhaseFactor) where {T<:IEEE754Float}
    phase == posRea && (return coeff)
    x, y = reim(coeff)

    #> For finite inputs, preserve the signs of zero from complex multiplication
    zx, zy = copysign(zero(T), x), copysign(zero(T), y)
    product, rotated = if phase == posImg
        Complex(zx - y, x + zy), Complex(-y, x)
    elseif phase == negRea
        Complex(-x - zy, zx - y), -coeff
    else
        Complex(zx + y, zy - x), Complex(y, -x)
    end

    #> A nonfinite component contributes only to its rotated position
    canonicalizeNaN(ifelse(isfinite(coeff), product, rotated))
end

function applyPhase(coeff::Complex{T}, phase::PhaseFactor) where {T<:SignedReal}
    phase == posRea && (return coeff)

    #> Rotate the components without rounding or multiplying an infinity by zero
    x, y = reim(coeff)
    rotated = if phase == posImg
        Complex(adaptNeg(y), x)
    elseif phase == negRea
        adaptNeg(coeff)
    else
        Complex(y, adaptNeg(x))
    end
    if T === BigFloat && isone(coeff)
        #> A unit coefficient takes the positive zero of the phase
        a, b = reim(rotated)
        rotated = Complex(condNeg( a, iszero(a) && signbit(a) ),
                          condNeg( b, iszero(b) && signbit(b) ))
    end
    canonicalizeNaN(rotated)
end


function transferPhase!(str::PauliStr, coeff::C) where {C<:Complex{<:SignedReal}}
    phase = str.phase

    if phase != posRea
        coeff = applyPhase(coeff, phase)
        str.phase = posRea #> Reset only after successful phase absorption
    end

    str => coeff
end


"""
    sortStrings!(strs::AbstractVector{PauliStr}, 
                 coeffs::AbstractVector{<:Union{T, Complex{T}}}, 
                 considerCoeff::Bool=true) where {T<:SignedReal} -> Nothing

Sort `strs` into ascending order and apply the same permutation to the parallel `coeffs`, 
in place. When `considerCoeff=true` (default), ties among equal strings are broken by 
`(`[`$(evalMagnitude|>repr)(c)`](@ref)`, real(c), imag(c))` of the corresponding 
coefficient `c`, yielding a total order even when duplicate strings are present; otherwise, 
the strings alone form the sort key ordered by `isless(::PauliStr, ::PauliStr)`, and equal 
strings keep their relative input order (the sort is stable). Both vector arguments are 
mutated and must share the same length.

!!! info
    The phase of each Pauli string inside `strs` is not absorbed to the corresponding 
    element of `coeffs` for coefficient-wise comparison. Instead, it stays inside each 
    string for string-wise comparison. To transfer a phase to its coefficient, resort to 
    [`absorbPhases!`](@ref).
"""
function sortStrings!(strs::AbstractVector{PauliStr}, 
                      coeffs::AbstractVector{<:SRealOrComplex}, considerCoeff::Bool=true)
    nTerm = length(strs)
    if nTerm != length(coeffs)
        throw(ArgumentError("`strs` and `coeffs` should have the same length."))
    end

    if nTerm > 0
        #> Sort the indices of Pauli strings by evaluating their sort keys once per term
        scope = sortPermStrings(strs, ifelse(considerCoeff, coeffs, missing))

        #> Update elements in `coeffs` and `strs` using sorted `scope`
        #> `scope` is shifted when `coeffs` & `strs` are not one-based indexed
        #> `dumpTo!` is used since the permuted copies are always one-based indexed
        iFirst1 = firstindex(strs)
        iFirst2 = firstindex(coeffs)
        iFirst1 == 1 || (scope .+= iFirst1 - 1) #> Elements of `scope` are one-based indices
        dumpTo!(strs, strs[scope])
        iFirst2 == iFirst1 || (scope .+= iFirst2 - iFirst1)
        dumpTo!(coeffs, coeffs[scope])
    end

    nothing
end

#> Stable permutation of the (one-based) positions in `strs` that sorts `strs` following 
#> the rules used by `isless(::PauliStr, ::PauliStr)`. When all `PauliStr` in `strs` are 
#> bit-plain (verified by `isPlainPauliStr`) a specialized fast path is executed. When 
#> `coeffs` is not `Missing`, it participates in sorting as secondary keys.
function sortPermStrings(strs::AbstractVector{PauliStr}, 
                         coeffs::MissingOr{AbstractVector{<:SRealOrComplex}}=missing)
    nTerm = length(strs)
    scope = collect(1:nTerm)
    includeCoeffs = !ismissing(coeffs)

    if includeCoeffs && nTerm != length(coeffs)
        throw(ArgumentError("`strs` and `coeffs` should have the same length."))
    end

    if all(isPlainPauliStr, strs)
        strKeys = map(genPlainPauliStrKey, strs)
        sort!(scope, by=i->(@inbounds strKeys[begin+i-1]), alg=Base.Sort.DEFAULT_STABLE)
    else
        siteWeightKeys = [(countSites(str), countWeight(str)) for str in strs]
        function comparePStr(i::Int, j::Int) #> Mirror `Base.isless(::PauliStr, ::PauliStr)`
            @inbounds begin
                iS,   iW   = siteWeightKeys[begin+i-1]
                jS,   jW   = siteWeightKeys[begin+j-1]
                iStr, jStr = strs[begin+i-1], strs[begin+j-1]
            end
            iS != jS && (return (iS < jS))
            iW != jW && (return (iW < jW))
            directOrderPauliStr(iStr, jStr) #> Equal site counts since `iS == jS`
        end
        sort!(scope, lt=comparePStr, alg=Base.Sort.DEFAULT_STABLE)
    end

    if includeCoeffs #> Local sort at the end performs better than full sort at the start
        function indexCoeff(k::Int)
            @inbounds pStrCoeff = coeffs[begin+k-1]
            genCoeffCompKey(pStrCoeff)
        end

        iStart = 1
        @inbounds while iStart < nTerm
            str = strs[begin+scope[begin+iStart-1]-1]
            iFinal = iStart

            #> Find the equal strings in `iStart:iFinal`
            while iFinal < nTerm && strs[begin+scope[begin+iFinal]-1] == str
                iFinal += 1
            end

            if iFinal > iStart #> Do local coefficient sort within `iStart:iFinal`
                sector = @view scope[(begin+iStart-1):(begin+iFinal-1)]
                sort!(sector, by=indexCoeff, alg=Base.Sort.DEFAULT_STABLE)
            end

            iStart = iFinal + 1
        end
    end

    scope
end


"""
    sanitize!(str::PauliStr) -> PauliStr

Sanitize `str` in place by clearing all bits beyond explicit site count `str.n` in `str.x` 
and `str.z` (i.e., the padding bits), and return `str`. The sites in `1:str.n` and the 
string phase are unchanged. The call has no effect when `str.n` is a multiple of 
`8 * sizeof(UInt)`, including zero.

# Examples
```jldoctest
julia> str = pauli"-iX";

julia> str.z[end] |= UInt(2);

julia> sanitize!(str) === str && str == pauli"-iX"
true
```
"""
sanitize!(str::PauliStr) = clearPaddingBits!(str, length(str.x), str.n)

function clearPaddingBits!(str::PauliStr, iWord::Int, iSite::Int, 
                           iWordMax::Int=length(str.x))
    nSitePerWord = 8 * sizeof(UInt)
    remSites = iSite & (nSitePerWord - 1) #>> More efficient than `str.n % nSitePerWord`
    if !iszero(remSites)
        mask = (one(UInt) << remSites) - one(UInt) #>> Last `remSites` bits are one
        str.x[begin+iWord-1] &= mask
        str.z[begin+iWord-1] &= mask
    end

    for w in (iWord+1):iWordMax #>> Every word in `(iWord+1):iWordMax` is also cleared
        str.x[begin+w-1] &= zero(UInt)
        str.z[begin+w-1] &= zero(UInt)
    end

    str
end

"""
    sanitize!(h::PauliSum{T}) where {T<:SignedReal} -> PauliSum{T}

Sanitize all strings stored in `h` in place and return `h`. This function preserves the 
term order and coefficients and does not merge terms. See also [`canonicalize!`](@ref).
"""
function sanitize!(h::PauliSum)
    foreach(sanitize!, h.str)
    h
end


function isSanitized(op::PauliStr)
    nFull, remSites = divrem(unsigned(countSites(op)), UInt(8sizeof(UInt)))
    #> Both fixed-size buffers contain a partial word iff the remainder is nonzero.
    iszero(remSites) && (return true)
    @inbounds iszero((op.x[begin+nFull] | op.z[begin+nFull]) >> remSites)
end

#> A read-only buffer for comparisons and rebuilding. Copy only strings with nonzero 
#> padding, at their original site counts so that no padding bit becomes a site.
function sanitize(strs::Memory{PauliStr})
    clean = strs
    for (i, str) in enumerate(strs)
        isSanitized(str) && continue
        clean === strs && (clean = copy(strs)) #> Only make a copy when needing to sanitize
        clean[begin+i-1] = PauliStr(str)
    end
    clean
end



"""
    isCanonical(h::PauliSum, checkSimplification::Bool=false; 
                checkSanitization::Bool=true) -> Bool

Return `true` if `h` is in the [canonical form](@ref `PauliSum`), and `false` otherwise. 
With `checkSimplification=true`, every coefficient must also be nonzero.

With `checkSanitization=true` (the default), an unsanitized `PauliStr` in `h` causes an 
`ArgumentError`, even if another term already rules out the requested form. With 
`checkSanitization=false`, the function skips this check and can return `false` at the 
first violation of the canonical form.

!!! warning
    Set `checkSanitization=false` only if every `PauliStr` in `h` is guaranteed to be 
    sanitized. Otherwise, nonzero padding can change the apparent weights or order of the 
    strings and hide duplicates. The result can be a false positive or a false negative. If 
    in doubt, keep the default or call [`sanitize!(h)`](@ref `sanitize!`) first.

If `h` is sanitized and no coefficient contains a NaN, `isCanonical(h)` 
is equivalent to `h == PauliSum(h, false)` and `isCanonical(h, true)` to 
`h == PauliSum(h)`, provided the respective constructors succeed.

# Examples
```jldoctest
julia> h1 = pauli"XXIX" + 2.0*pauli"XXIX";

julia> isCanonical(h1, true)
true

julia> h2 = PauliSum([pauli"XXIX", pauli"XXIX"], [3, -3], false);

julia> isCanonical(h2) && !isCanonical(h2, true)
true

julia> isCanonical(h2, true; checkSanitization=false)
false

julia> h2 == PauliSum(h2, false) && h2 != PauliSum(h2)
true
```
"""
function isCanonical(h::PauliSum, checkSimplification::Bool=false; 
                     checkSanitization::Bool=true)::Bool
    function checkString(str::PauliStr, i::Int)
        isSanitized(str) || throw(ArgumentError("String $i in `h` is unsanitized."))
    end

    strs = h.str
    n = if checkSanitization
        countCanonicalPrefix(checkString, strs)
    else
        countCanonicalPrefix(Returns(true), strs)
    end

    nStr = length(strs)
    if n == nStr
        return (!checkSimplification || all(!iszero, h.coeff))
    end

    #> `n+1 <= nStr` strings passed the sanitization check before failing the form check
    if checkSanitization
        for i in (n+2):nStr
            checkString(strs[begin+i-1], i)
        end
    end

    false
end

#> Count consecutive strings passing both the supplied `check` and the canonical order
function countCanonicalPrefix(check::F, strs::Memory{PauliStr}) where {F}
    isempty(strs) && (return 0)
    prevStr = first(strs)
    nSite = countSites(prevStr)
    prevWeight = -1 #> Strictly below the weight of any string, including the identity

    for (i, str) in enumerate(strs)
        if !(check(str, i) && str.phase == posRea && countSites(str) == nSite)
            return (i - 1)
        end
        if !isone(length(strs))
            #> Reuse each weight in the next comparison under the order of `isless`
            weight = countWeight(str)
            weight < prevWeight && (return (i-1))
            if weight == prevWeight && !directOrderPauliStr(prevStr, str)
                return (i - 1)
            end
            prevStr, prevWeight = str, weight
        end
    end

    length(strs)
end


#> Check the requested form of `h`. With `checkForm=false`, `requireSanitized` alone 
#> determines whether to reject unsanitized strings. Return `nothing` on success.
function checkPauliOpForm(h::PauliSum, checkForm::Bool=true;
                          checkSimplification::Bool=false, requireSanitized::Bool=false)
    if checkForm
        isCanonical(h, checkSimplification) && (return nothing)
        errText1, errText2 = if checkSimplification
            ("simplified", 
             "simplify `h` first using a `PauliSum` constructor with `simplification=true`")
        else
            ("canonical", 
             "canonicalize `h` first (in place via `canonicalize!`, or by rebuilding it "*
             "via `PauliSum(h, false)`)")
        end
        throw(ArgumentError("`h` failed the check of being in the $errText1 form. To pass "*
                            "this check, $errText2."))
    elseif requireSanitized && !all(isSanitized, h.str)
        throw(ArgumentError("`h` contains an unsanitized string."))
    end

    nothing
end


"""
    canonicalize!(h::PauliSum) -> PauliSum

Sanitize `h` and restore its [canonical form](@ref `PauliSum`) in place. Absorb each 
phase into the corresponding coefficient and sort the terms by their strings. Each 
string retains its explicit sites and site count. All terms are retained, including 
those with zero coefficients. On success the function returns `h` and 
[`isCanonical(h)`](@ref `isCanonical`) returns `true`.

If the strings have different site counts or two strings agree on every explicit site 
regardless of phase and padding, the function throws an `ArgumentError` before changing 
`h`. To rebuild such a sum, use `PauliSum(h, false)`.

If absorbing a phase into an exact coefficient overflows, the function throws an 
`OverflowError` and leaves `h` unchanged.

# Examples
```jldoctest
julia> h = PauliSum([pauli"X"], 1);

julia> only(h.str).z[end] |= UInt(2);

julia> isCanonical(h)
ERROR: ArgumentError: String 1 in `h` is unsanitized.
[...]

julia> canonicalize!(h) === h && isCanonical(h) && only(h.str) == pauli"X"
true
```
"""
function canonicalize!(h::PauliSum)
    proveCanonical(h) && (return h)
    strs, coeffs = h.str, h.coeff
    if !allEqualSiteCounts(strs)
        throw(ArgumentError("The strings of `h` have different site counts. Rebuild "*
                            "via `PauliSum(h, false)`."))
    end

    #> Check for duplicates without mutating the input. Phase is the last sort key, 
    #> so absorbing phases preserves this permutation once duplicates are ruled out.
    clean = sanitize(strs)
    scope = sortPermStrings(clean)
    if !allUniquePauliBits(clean, scope)
        throw(ArgumentError("The terms of `h` with identical site operators cannot "*
                            "be merged in place. Rebuild `h` via `PauliSum(h, false)`."))
    end

    absorbPhases!(strs, coeffs) #> Check exact coefficients for overflow before mutation
    clean === strs || foreach(sanitize!, strs)
    copyto!(strs, strs[scope])
    copyto!(coeffs, coeffs[scope])
    h
end

#> Internal canonical-form and sanitization check without throwing
function proveCanonical(h::PauliSum, checkSimplification::Bool=false)
    (countCanonicalPrefix((str, i)->isSanitized(str), h.str) == length(h.str)) && 
    (!checkSimplification || all(!iszero, h.coeff))
end


#> Internal function for efficient Pauli-bit checking
function allEqualSiteCounts(strs::AbstractVector{PauliStr})
    if isempty(strs)
        true
    else
        nSite = (countSites∘first)(strs)
        all(str->(countSites(str) == nSite), strs)
    end
end


#> Strings equal up to phase are adjacent under the permutation from `sortPermStrings`
function allUniquePauliBits(strs::AbstractVector{PauliStr},
                            scope::AbstractVector{Int}=sortPermStrings(strs))
    for i in 2:length(scope)
        a = strs[begin+scope[begin+i-2]-1]
        b = strs[begin+scope[begin+i-1]-1]
        compareSites(a, b) && (return false)
    end
    true
end


#> Lazy canonicalization that potentially references the `PauliStr` stored in `h`
function lazyCanonicalize(h::PauliSum, simplification::Bool=false)
    proveCanonical(h, simplification) && (return h)
    strs = sanitize(h.str)
    if strs === h.str && all(str->str.phase == posRea, strs) &&
       allEqualSiteCounts(strs) && !(simplification && any(iszero, h.coeff))
        scope = sortPermStrings(strs)
        if allUniquePauliBits(strs, scope)
            res = PauliSum(_->true, h, false)
            for (i, j) in enumerate(scope)
                res.str[begin+i-1] = strs[begin+j-1]
                res.coeff[begin+i-1] = h.coeff[begin+j-1]
            end
            return res
        end
    end

    PauliSum(strs, h.coeff, simplification)
end

lazyCanonicalize(s::PauliStr, ::Bool=false) = 
PauliSum(genMemory(s), (one∘getCoreDataType)(PauliStr))


#> A modest formatter that only performs a lazy canonicalization on `h` when the 
#> mathematical expression of `PauliSum(h)` is equivalent to that of `h`. In other words, 
#> for `T<:AbstractFloat` the canonicalization proceeded cannot contain term merging, which 
#> is subject to rounding errors. When such canonicalization cannot be done, the function 
#> returns `false=>h`; otherwise, it returns `true=>lazyCanonicalize(h, simplification)`.
function toExactCanonicalForm(h::PauliSum{T}, simplification::Bool=false
                              )::Pair{Bool, PauliSum{T}} where {T<:SignedReal}
    if T <: AbstractFloat
        hLocal = lazyCanonicalize(h, false) #> zero-coeff terms have to be kept
        if countStrings(hLocal) < countStrings(h) #> Term count is only affected by merging
            false => h
        elseif simplification && any(iszero, hLocal.coeff)
            true => PauliSum(pair->!iszero(pair.second), hLocal, false)
        else
            true => hLocal
        end
    else
        true => lazyCanonicalize(h, simplification)
    end
end

toExactCanonicalForm(s::PauliStr, ::Bool=false) = (true => lazyCanonicalize(s))

#> A type-imposed version of the same modest formatter. Specifically, `op` is first rebuilt 
#> as `opNew` with the imposed core data type `T`, then the same criteria (plus exact term 
#> coefficient-matching for `T<:AbstractFloat`) are applied to `opNew` to determine whether 
#> it is an exact copy of `op`, and return the correspondingly formatted `Pair`.
function toExactCanonicalForm(::Type{T}, op::PauliStr, ::Bool=false) where {T<:SignedReal}
    if T <: getCoreDataType(PauliStr)
        toExactCanonicalForm(op)
    else
        true => PauliSum(genMemory(op), one(T))
    end::Pair{Bool, PauliSum{T}}
end

function toExactCanonicalForm(::Type{T}, op::PauliSum, simplification::Bool=false
                              )::Pair{Bool, PauliSum{T}} where {T<:SignedReal}
    if T <: (getCoreDataType∘typeof)(op)
        toExactCanonicalForm(op, simplification)
    else
        coeffs = convert(Memory{Complex{T}}, op.coeff) #> Conversion before term merging
        opNew = PauliSum(T, op.str, coeffs, false)

        if T <: AbstractFloat && 
           (coeffs != op.coeff || countStrings(opNew) < countStrings(op))
            false => opNew #> `opNew` is not an exact copy of `op`
        elseif simplification && any(iszero, opNew.coeff)
             true => PauliSum(pair->!iszero(pair.second), opNew, false)
        else
             true => opNew #> Exact core-data types allow canonicalization
        end
    end
end


"""
    curtail(h::PauliSum{T}, tolerance::Real=(T<:AbstractFloat ? 8eps(T) : zero(T)); 
            relative::Bool=false, inclusive::Bool=false, checkForm::Bool=true
            ) where {T<:SignedReal} -> 
    PauliSum{T}

Return a filtered shallow copy of `h` with negligible terms removed. A term with
coefficient `c` is kept when

    $(evalMagnitude|>repr)(c) >  threshold    # `inclusive == false`
    $(evalMagnitude|>repr)(c) >= threshold    # `inclusive == true`

A negative or NaN `tolerance` raises a `DomainError`. By default (`relative=false`), 
`threshold` is `tolerance` itself, with its original type and value.

When `relative=true`, `h` is nonempty, and `tolerance` is nonzero, let
`scalar=maximum($(evalMagnitude|>repr), h.coeff)`. If `isone(scalar)`, both settings of
`relative` use `tolerance` directly as `threshold`. Otherwise, `threshold` is set to 
`scalar` when `isone(tolerance)` and the product `tolerance * scalar` in all other cases.

A zero tolerance always gives a zero threshold without computing the maximum.
For `T<:$IEEE754Float`, computing the relative threshold with a nonzero tolerance
throws an `OverflowError` if all coefficient components are finite but the maximum
magnitude evaluates to infinity.

For floating-point `T`, the default `tolerance` is `8eps(T)`, a small multiple of the
machine epsilon intended to discard round-off residuals from operator assembly when the
coefficients are well conditioned. Otherwise, the default `tolerance` is `zero(T)`.

By default (`checkForm=true`), `h` must be in the canonical form (verified via
[`isCanonical`](@ref)), which the returned sum then inherits. With `checkForm=false`,
the canonical-form check is skipped and the returned sum keeps the term order of `h`. In 
either case `h` must be sanitized or an `ArgumentError` is thrown.

# String ownership
The retained terms remain in `h`'s order, and the returned sum's coefficients are held in 
an independent buffer. Its `PauliStr`s, however, are NOT reconstructed (deep-copied). In 
other words, the returned sum's `.str` entries are the same (subsets of) `PauliStr` held 
by `h.str`.
"""
function curtail(h::PauliSum{T}, tolerance::Real=(T<:AbstractFloat ? 8eps(T) : zero(T)); 
                 relative::Bool=false, inclusive::Bool=false, checkForm::Bool=true
                 ) where {T<:SignedReal}
    tolerance >= 0 || throw(DomainError(tolerance, "`tolerance` must be non-negative."))

    coeffs = h.coeff
    #> A zero tolerance needs no maximum and avoids multiplying zero by infinity
    scalar = if !relative || isempty(coeffs) || iszero(tolerance)
        one(T)
    elseif T <: Union{Float32, Float64}
        #> Unsigned bits preserve the order of nonnegative IEEE values. For each real 
        #> or purely imaginary term, a | b encodes its magnitude and min(a, b) is zero.
        U = T === Float64 ? UInt64 : UInt32
        largest = offAxis = zero(U)
        @inbounds @simd for i in eachindex(coeffs)
            x, y = reim(coeffs[i])
            a, b = reinterpret(U, abs(x)), reinterpret(U, abs(y))
            largest = max(largest, a | b)
            offAxis |= min(a, b)
        end
        #> Use the original reduction for general complex or nonfinite input.
        peak = reinterpret(T, largest)
        iszero(offAxis) && isfinite(peak) ? peak : maximum(evalMagnitude, coeffs)
    else
        maximum(evalMagnitude, coeffs)
    end
    if T <: IEEE754Float && isinf(scalar) && all(isfinite, coeffs)
        #> Selection normally validates the input. Preserve the error order here too.
        checkPauliOpForm(h, checkForm; requireSanitized=true)
        throw(OverflowError("The largest coefficient magnitude overflows `$T`."))
    end

    #> Multiplying by one can round the other operand and change which terms tie
    threshold = if isone(scalar)
        tolerance
    elseif isone(tolerance)
        scalar
    else
        adaptMul(tolerance, scalar)
    end

    PauliSum(h, checkForm) do term
        value = evalMagnitude(term.second)
        inclusive ? value >= threshold : value > threshold
    end
end


#> Bit order style: MSB-left (MSB ... LSB)
function alignWords(offset::Int, sourceLSB::T, sourceMSB::T) where {T<:BitUInteger}
    nBitPerWord = 8 * sizeof(T)
    piece1 = (sourceLSB >> offset)                #> EDCBA -> 00EDC (offset = 2)
    piece2 =  sourceMSB << (nBitPerWord - offset) #> SRQPO -> PO000
    piece1 | piece2                               #>          POEDC
end

function mergeWords(offset::Int, sourceLSB::T, sourceMSB::T) where {T<:BitUInteger}
    keptLSB = ~(typemax(T) << offset) & sourceLSB #> EDCBA -> 000BA (offset = 2)
    keptMSB =  (typemax(T) << offset) & sourceMSB #> SRQPO -> SRQ00
    keptMSB | keptLSB                             #>          SRQBA
end


"""
    shiftBits!(words::AbstractVector{T}, wordShift::Int, bitOffset::Int, 
               forward::Bool=true) where {T<:$BitUInteger} -> 
    typeof(words)

Shift the bits packed in `words` in place by a total of `wordShift` whole words plus
`bitOffset` bits, treating the buffer as one contiguous bit string in which the
least-significant bit of the lowest-indexed word comes first. The mutated `words` is
returned. The element type `T<:$BitUInteger` determines the word width at `8*sizeof(T)` 
bits.

The optional argument `forward` selects the direction of the shift:
- `forward = true` moves bits toward the most-significant end. The in-word shift (specified 
  by `bitOffset`) direction is from the least significant bit (LSB) to the most significant 
  bit (MSB) (e.g., a 2-bit shift sends `0b0011` to `0b1100`); the shift across words moves 
  from the lower index to higher index (e.g., `[w1, w2, _]` becomes `[_, w1, w2]`).
- `forward = false` is the exact reverse, moving bits toward the least-significant end.

Bits pushed past either boundary are dropped and vacated positions are filled with zeros, 
so `length(words)` is preserved. `wordShift` must be non-negative and `bitOffset` must 
satisfy `0 <= bitOffset < 8*sizeof(T)`.
"""
function shiftBits!(words::AbstractVector{T}, wordShift::Int, bitOffset::Int, 
                    forward::Bool=true) where {T<:BitUInteger}
    wordShift < 0 && throw(DomainError(wordShift, "`wordShift` must be non-negative."))
    nBitPerWord = 8 * sizeof(T)
    if bitOffset >= nBitPerWord || bitOffset < 0
        throw(DomainError(bitOffset, "`0 <= bitOffset < $nBitPerWord` must hold true."))
    end

    nWord = length(words)
    offset, shift, wordIndexRange = if forward
        (mod(-bitOffset, nBitPerWord), -!iszero(bitOffset) - wordShift, nWord:-1:1)
    else
        (     bitOffset,                                     wordShift, 1: 1:nWord)
    end

    #> Alignment for bit words `w[bitOrder, wordIndex]` (`offset=1`, `nBitPerWord=4`):
    #>> ...|w[1,i      ] w[2,i      ] w[3,i      ] w[4,i        ]|w[1,i+1      ] ...
    #>> ... w[2,i+shift] w[3,i+shift] w[4,i+shift]|w[1,i+1+shift] w[2,i+1+shift] ...
    @inbounds for i in wordIndexRange
        j = i + shift
        pieceLo = (1 <= j <= nWord) ? words[begin+j-1] : zero(T)
        words[begin+i-1] = if iszero(offset)
            pieceLo
        else
            pieceHi = (1 <= j + 1 <= nWord) ? words[begin+j] : zero(T)
            alignWords(offset, pieceLo, pieceHi)
        end
    end

    words
end


"""
    shift!(str::PauliStr, nShift::Integer, lowToHigh::Bool=true) -> PauliStr

Shift the single-site operators in `str` along the site axis by `nShift` sites, in place, 
and return the mutated `str`. When `lowToHigh=true` (default) the operators move toward 
higher site indices (i.e., a *right* shift): the operator on site `k` is moved to site 
`k + nShift`, and anything pushed above site `str.n` is discarded. Similarly, when 
`lowToHigh=false` the operators move toward lower site indices (a *left* shift). Vacated 
sites are refilled with the identity, the site count `str.n` is preserved, and the overall 
`.phase` is left unchanged.

!!! note
    With `lowToHigh=false`, bits outside the explicit sites (i.e., the padding bits) can 
    move into them. Thus, to avoid unexpected bit shifting for an unsanitized `str`, call 
    [`sanitize!(str)`](@ref `sanitize!`) before shifting. Sanitizing afterward cannot 
    restore those sites.

# Examples
```jldoctest
julia> shift!(pauli"IIXXII", 3, false)   #> left  shift: site 4 → site 1, site 3 dropped
+X₁  (6 sites)

julia> shift!(pauli"IIXXII", 3, true)    #> right shift: site 3 → site 6, site 4 dropped
+X₆  (6 sites)
```
"""
function shift!(str::PauliStr, nShift::Integer, lowToHigh::Bool=true)
    nShiftInt = toBitIntData(nShift, :nShift)
    nShiftInt < 0 && throw(DomainError(nShift, "`nShift` must be non-negative."))
    (iszero(nShiftInt) || iszero(str.n)) && return str #> Nothing to shift

    nSitePerWord = 8 * sizeof(UInt)
    wordShift, bitOffset = divrem(nShiftInt, nSitePerWord)
    shiftBits!(str.x, wordShift, bitOffset, lowToHigh)
    shiftBits!(str.z, wordShift, bitOffset, lowToHigh)

    sanitize!(str) #> Clear any bits moved into the padding region past site `str.n`
end


"""
    pasteBits!(dstWords::AbstractVector{T}, dstBitIdxLo::Int, 
               srcWords::AbstractVector{T}, srcBitIdxLo::Int, 
               nBit::Int) where {T<:$BitUInteger} -> 
    typeof(dstWords)

Copy `nBit` consecutive bits from `srcWords`, beginning at the 1-based bit index 
`srcBitIdxLo`, into `dstWords` beginning at the bit index `dstBitIdxLo`, in place, and 
then return the mutated `dstWords`. Both `dstWords` and `srcWords` are treated as one 
contiguous bit string in which the least-significant bit of the lowest-indexed word comes 
first, with the word width set by the element type at `8*sizeof(T)` bits. Every bit of 
`dstWords` outside the written window keeps its original value.

`nBit` must be non-negative, and each of `dstBitIdxLo` and `srcBitIdxLo` must be within 
the bit capacity of its buffer. `nBit` is allowed to exceed the number of bits available 
in `dstWords` or `srcWords`, in which case the excess bits (on the more significant 
side) are dropped upon pasting.

!!! warning
    `dstWords` and `srcWords` must not share any underlying data; otherwise, the 
    copy-pasted result may be corrupted.
"""
function pasteBits!(dstWords::AbstractVector{T}, dstBitIdxLo::Int, 
                    srcWords::AbstractVector{T}, srcBitIdxLo::Int, nBit::Int) where 
                   {T<:BitUInteger}
    nBitPerWord = 8 * sizeof(T)
    nWordDst = length(dstWords)
    nWordSrc = length(srcWords)
    nBitMaxDst = (nBitPerWord * nWordDst)
    nBitMaxSrc = (nBitPerWord * nWordSrc)

    0 <= nBit || throw(DomainError(nBit, "`nBit` must be non-negative."))
    (1 <= dstBitIdxLo <= nBitMaxDst) || 
    throw(DomainError(dstBitIdxLo, "`dstBitIdxLo` must be in 1:$nBitMaxDst."))
    (1 <= srcBitIdxLo <= nBitMaxSrc) || 
    throw(DomainError(srcBitIdxLo, "`srcBitIdxLo` must be in 1:$nBitMaxSrc."))

    iszero(nBit) && (return dstWords)

    #> `nBit` shall not go out of bound for both `dstWords` and `srcWords`. This clamp is 
    #>  the sole guarantor of every `@inbounds` fetch below being safe.
    nBit = min(nBit, nBitMaxDst-dstBitIdxLo+1, nBitMaxSrc-srcBitIdxLo+1)

    dstWordIdxLo, dstBitPosLo = fldmod1(dstBitIdxLo,        nBitPerWord)
    dstWordIdxHi, dstBitPosHi = fldmod1(dstBitIdxLo+nBit-1, nBitPerWord)
    wordShift, bitOffset = fldmod(srcBitIdxLo - dstBitIdxLo, nBitPerWord) #> bitOffset >= 0
    #>> srcBitIdx = dstBitIdx + wordShift * nBitPerWord + bitOffset

    oldHead = dstWords[begin+dstWordIdxLo-1]
    oldTail = dstWords[begin+dstWordIdxHi-1]

    #> Least-significant and most-significant words
    singleWordPaste = (dstWordIdxLo == dstWordIdxHi)
    @inbounds for (isMSW, dstWordIdx, nCover) in zip((false, true), 
                                                     (dstWordIdxLo, dstWordIdxHi), 
                                                     (dstBitPosLo-1, dstBitPosHi))
        srcWordIdx = dstWordIdx + wordShift

        newWord = if singleWordPaste && isMSW #> Tail pass re-reads the head pass's write
            dstWords[begin+dstWordIdx-1]
        elseif iszero(bitOffset) #> Word-by-word aligned case
            srcWords[begin+srcWordIdx-1]
        else
            pieceLo = ((isMSW || 1<=srcWordIdx) ? srcWords[begin+srcWordIdx-1] : zero(T))
            pieceHi = ( (srcWordIdx < nWordSrc) ? srcWords[begin+srcWordIdx  ] : zero(T))
            alignWords(bitOffset, pieceLo, pieceHi)
        end

        wordLo, wordHi = isMSW ? (newWord, oldTail) : (oldHead, newWord)
        newWord = mergeWords(nCover, wordLo, wordHi)
        dstWords[begin+dstWordIdx-1] = newWord
    end

    #> Sandwiched words
    if iszero(bitOffset) #> Word-by-word aligned case
        nSandwiched = dstWordIdxHi - dstWordIdxLo - 1
        if nSandwiched > 0
            copyto!(dstWords, firstindex(dstWords)+dstWordIdxLo, 
                    srcWords, firstindex(srcWords)+dstWordIdxLo+wordShift, nSandwiched)
        end
    else
        @inbounds for dstWordIdx in (dstWordIdxLo+1):(dstWordIdxHi-1)
            srcWordIdx = dstWordIdx + wordShift
            pieceLo = srcWords[begin+srcWordIdx-1]
            pieceHi = srcWords[begin+srcWordIdx  ]
            newWord = alignWords(bitOffset, pieceLo, pieceHi)
            dstWords[begin+dstWordIdx-1] = newWord
        end
    end

    dstWords
end


"""
    paste!(dst::PauliStr, dstStart::Integer, src::PauliStr, 
           srcRange::UnitRange{<:Integer}=1:src.n; lowToHigh::Bool=true) -> PauliStr

Overwrite a contiguous window of `dst`'s sites with the single-site Pauli operators that 
`src` holds over the site range `srcRange`, in place, and then return the mutated `dst`. 
The phase of `dst` (`dst.phase`) is left untouched. When `lowToHigh=true` (default), site 
`first(srcRange)` of `src` lands on site `dstStart` of `dst`, with the remaining selected 
sites extending toward higher site indices; when `lowToHigh=false`, site `last(srcRange)` 
of `src` lands on site `dstStart`, with the remaining selected sites extending toward lower 
site indices. In either direction, the selected sites of `src` that fall outside `1:dst.n` 
are truncated. `dstStart` must be in `1:dst.n`, and a non-empty `srcRange` must be in 
`1:src.n`.

# Mechanism illustration (e.g., `[b1, b2, b3]` represents a three-site `dst`):
```text
lowToHigh = true  (dstStart=2):    lowToHigh = false (dstStart=1):
    dst: [b1, b2, b3] (initial)        dst:         [b1, b2, b3] (initial)
    src:     [c1, c2, c3]              src: [c1, c2, c3]
    dst: [b1, c1, c2] (result)         dst:         [c3, b2, b3] (result)

lowToHigh = true  (dstStart=2, srcRange=2:3):
    dst: [b1, b2, b3] (initial)
    src:     [c2, c3] (site 1 of `src` deselected)
    dst: [b1, c2, c3] (result)
```
"""
function paste!(dst::PauliStr, dstStart::Integer, 
                src::PauliStr, srcRange::UnitRange{<:Integer}=1:src.n; lowToHigh::Bool=true)
    dstStartInt = toBitIntData(dstStart, :dstStart)
    srcRangeInt = toBitIntData(srcRange, :srcRange)

    nSiteDst = dst.n
    if !(1 <= dstStartInt <= nSiteDst)
        throw(DomainError(dstStart, "`dstStart` must be in 1:$(nSiteDst)."))
    end

    isempty(srcRangeInt) && (return dst)

    nSiteSrc = src.n
    srcSiteLo = first(srcRangeInt)
    if !(1 <= srcSiteLo && last(srcRangeInt) <= nSiteSrc)
        throw(DomainError(srcRange, "A non-empty `srcRange` must be in 1:$nSiteSrc."))
    end

    #> The length fits in `Int` once both endpoints are within the source
    nSitePasted = length(srcRangeInt)
    dst === src && (src = PauliStr(src)) #> Ensure buffer ownership invariant

    shiftedStart = dstStartInt - (lowToHigh ? 0 : nSitePasted)
    dstSiteLo = if shiftedStart < 0 #> Lower-side truncation for `src`
             nSitePasted += shiftedStart
            srcSiteLo -= shiftedStart
            1
        else
            shiftedStart + Int(!lowToHigh)
        end

    nSitePasted = min(nSitePasted, nSiteDst - dstSiteLo + 1) #> Truncate sites at `dst.n`

    pasteBits!(dst.x, dstSiteLo, src.x, srcSiteLo, nSitePasted)
    pasteBits!(dst.z, dstSiteLo, src.z, srcSiteLo, nSitePasted)

    dst
end


"""
    stampBits!(dstWords::AbstractVector{T}, dstBitIdxLo::Int, bitVal::Bool, 
               nBit::Int) where {T<:$BitUInteger} -> 
    typeof(dstWords)

Overwrite `nBit` consecutive bits of `dstWords` with the constant `bitVal`, beginning at 
the 1-based bit index `dstBitIdxLo`, in place, and then return the mutated `dstWords`. 
`dstWords` is treated as one contiguous bit string in which the least-significant bit of 
the lowest-indexed word comes first, with the word width set by the element type at 
`8*sizeof(T)` bits. Every bit of `dstWords` outside the written window keeps its original 
value.

`nBit` must be non-negative, and `dstBitIdxLo` must be within the bit capacity of 
`dstWords`. `nBit` is allowed to exceed the number of bits available in `dstWords`, in 
which case the excess bits (on the more significant side) are dropped upon stamping.
"""
function stampBits!(dstWords::AbstractVector{T}, dstBitIdxLo::Int, bitVal::Bool, 
                    nBit::Int) where {T<:BitUInteger}
    nBitPerWord = 8 * sizeof(T)
    nBitMaxDst = nBitPerWord * length(dstWords)

    0 <= nBit || throw(DomainError(nBit, "`nBit` must be non-negative."))
    (1 <= dstBitIdxLo <= nBitMaxDst) || 
    throw(DomainError(dstBitIdxLo, "`dstBitIdxLo` must be in 1:$nBitMaxDst."))

    iszero(nBit) && (return dstWords)

    #> `nBit` shall not go out of bound for `dstWords`. This clamp is the sole guarantor 
    #>  of every `@inbounds` access below being safe.
    nBit = min(nBit, nBitMaxDst-dstBitIdxLo+1)

    dstWordIdxLo, dstBitPosLo = fldmod1(dstBitIdxLo,        nBitPerWord)
    dstWordIdxHi, dstBitPosHi = fldmod1(dstBitIdxLo+nBit-1, nBitPerWord)

    wordVal = bitVal ? typemax(T) : zero(T)
    oldHead = dstWords[begin+dstWordIdxLo-1]
    oldTail = dstWords[begin+dstWordIdxHi-1]

    #> Least-significant and most-significant words
    singleWordStamp = (dstWordIdxLo == dstWordIdxHi)
    @inbounds for (isMSW, dstWordIdx, nCover) in zip((false, true), 
                                                     (dstWordIdxLo, dstWordIdxHi), 
                                                     (dstBitPosLo-1, dstBitPosHi))
        #> Tail pass re-reads the head pass's write
        newWord = (singleWordStamp && isMSW) ? dstWords[begin+dstWordIdx-1] : wordVal
        dstWords[begin+dstWordIdx-1] = if iszero(nCover % nBitPerWord)
            newWord
        else
            wordLo, wordHi = isMSW ? (newWord, oldTail) : (oldHead, newWord)
            mergeWords(nCover, wordLo, wordHi)
        end
    end

    #> Sandwiched words
    @inbounds for dstWordIdx in (dstWordIdxLo+1):(dstWordIdxHi-1)
        dstWords[begin+dstWordIdx-1] = wordVal
    end

    dstWords
end


"""
    stamp!(dst::PauliStr, startSite::Integer, opSym::PauliSym, nSite::Integer=1; 
           lowToHigh::Bool=true) -> PauliStr

Overwrite a contiguous window of `nSite` sites of `dst` with the single-site Pauli 
operator `opSym::`[`PauliSym`](@ref), in place, and then return the mutated `dst`. The 
phase of `dst` (`dst.phase`) is left untouched. When `lowToHigh=true` (default), the window 
starts at site `startSite` and extends toward higher site indices; when `lowToHigh=false`, 
the window ends at site `startSite` and extends toward lower site indices. In either 
direction, the part of the window that falls outside `1:dst.n` is truncated. `startSite` 
must be in `1:dst.n`, and `nSite` must be non-negative.

# Mechanism illustration (e.g., `[b1, b2, b3]` represents a three-site `dst`):
```text
lowToHigh = true  (startSite=2, nSite=3):   lowToHigh = false (startSite=1, nSite=3):
    dst: [b1, b2, b3]     (initial)             dst:         [b1, b2, b3] (initial)
     op:     [op, op, op]                        op: [op, op, op]
    dst: [b1, op, op]     (result)              dst:         [op, b2, b3] (result)
```
"""
function stamp!(dst::PauliStr, startSite::Integer, opSym::PauliSym, nSite::Integer=1; 
                lowToHigh::Bool=true)
    startSiteInt = toBitIntData(startSite, :startSite)
    nSiteInt = toBitIntData(nSite, :nSite)

    nSiteDst = dst.n
    if !(1 <= startSiteInt <= nSiteDst)
        throw(DomainError(startSite, "`startSite` must be in 1:$(nSiteDst)."))
    end

    nSiteInt < 0 && throw(DomainError(nSite, "`nSite` must be non-negative."))
    iszero(nSiteInt) && (return dst)
    nSiteStamped = nSiteInt

    shiftedStart = startSiteInt - (lowToHigh ? 0 : nSiteStamped)
    dstSiteLo = if shiftedStart < 0 #> Lower-side truncation for the window
            nSiteStamped += shiftedStart
            1
        else
            shiftedStart + Int(!lowToHigh)
        end

    nSiteStamped = min(nSiteStamped, nSiteDst - dstSiteLo + 1) #> Truncate sites at `dst.n`

    xBit = (opSym == symX || opSym == symY)
    zBit = (opSym == symZ || opSym == symY)
    stampBits!(dst.x, dstSiteLo, xBit, nSiteStamped)
    stampBits!(dst.z, dstSiteLo, zBit, nSiteStamped)

    dst
end


"""
    reframe(h::PauliSum{T}, nSite::Integer=countSites(h); lowToHigh::Bool=true, 
            filler::PauliSym=symI, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

Return a `res::PauliSum{T}` by rebuilding each `PauliStr` in `h.str` as a `PauliStr` in 
`res.str` within a fixed frame of exactly `nSite` sites, i.e., a reframed string. `nSite` 
must be non-negative, and when `length(res.str) > 0`, `res` holds the following property:

    minimum(countSites, res.str) == countSites(res) == nSite

When `lowToHigh=true` (default), each single-site operator from the original string is 
placed site-by-site starting from the frame's low edge: the site-`k` operator of the 
reframed string `strR` is set to be the operator acting on site `k` in the original string 
`strO`. Conversely, when `lowToHigh=false`, the site-`k` operator in `strR` is set to be 
the operator acting on site [`countSites(strO)`](@ref `countSites`)` - nSite + k` in 
`strO`. In either case, every site in the frame not covered by the operators (including 
single-site identities) in the original string is assigned a `filler::`[`PauliSym`](@ref) 
operator, while any of those operators falling outside the frame is cropped away. 
Regardless of the value of `nSite`, each original string's phase information is transferred 
to the corresponding reframed string.

After the reframed strings are constructed, they are then collected (along with the 
coefficients associated with their respective original strings held by `h`) to construct 
`res::PauliSum{T}` in the canonical form. If `simplification=true`, the same simplification 
procedure used by the `PauliSum` constructor (when the same-named argument is set to 
`true`) is applied to `res` before it is returned. Depending on the specific choice of 
`filler`, or the value of `nSite` compared to `countSites(h)`, `res` may not be 
algebraically equivalent to `h`. Only when `filler=symI` and `nSite >= countSites(h)` is 
`res` guaranteed to represent the same operator as `h` (up to numerical round-off errors 
from merging equal strings, which cannot occur when `h` is in the canonical form).

# Mechanism illustration (`[c1, c2, c3]` represents a three-site string, `fl` the filler):
```text
lowToHigh = true  (nSite=5):    lowToHigh = false (nSite=5):
    old: [c1, c2, c3]               old:         [c1, c2, c3]
    new: [c1, c2, c3, fl, fl]       new: [fl, fl, c1, c2, c3]

lowToHigh = true  (nSite=2):    lowToHigh = false (nSite=2):
    old: [c1, c2, c3]               old: [c1, c2, c3]
    new: [c1, c2]                   new:     [c2, c3]
```

# String ownership
The returned sum does not reference any data in `h`: its coefficients are held in an 
independent buffer, and its `PauliStr`s are freshly constructed.

# Examples
```jldoctest
julia> h = PauliSum([pauli"XZ", pauli"YIX"], [1, 2]);

julia> countSites(h) #> The constructor has rebuilt `pauli"XZ"` onto 3 sites as `XZI`
3

julia> reframe(h, 5) == PauliSum([pauli"XZIII", pauli"YIXII"], [1, 2])
true

julia> reframe(h, 5, lowToHigh=false) == PauliSum([pauli"IIXZI", pauli"IIYIX"], [1, 2])
true
```
"""
function reframe(h::PauliSum, nSite::Integer=countSites(h); lowToHigh::Bool=true, 
                 filler::PauliSym=symI, simplification::Bool=true)
    nSiteInt = toBitIntData(nSite, :nSite)
    nSiteInt < 0 && throw(DomainError(nSite, "`nSite` must be non-negative."))

    coeffs = h.coeff
    strs = map(h.str) do oldStr
        newStr = PauliStr(nSiteInt, filler, oldStr.phase)
        if nSiteInt > 0
            iSiteStart = ifelse(lowToHigh, 1, nSiteInt)
            paste!(newStr, iSiteStart, oldStr; lowToHigh)
        end
        newStr
    end
    PauliSum(strs, coeffs, simplification)
end


"""
    compareBits(words1::AbstractVector{T}, words2::AbstractVector{T}, 
                bitWindow1::UnitRange{Int}, 
                bitWindow2::UnitRange{Int}=bitWindow1) where {T<:$BitUInteger} -> 
    Bool

Return whether the bits of `words1` in the 1-based bit-index window `bitWindow1` equal, 
position by position, the bits of `words2` in the window `bitWindow2` (by default, 
`bitWindow2=bitWindow1`). The two windows must have the same length, and the first index 
of each must be positive; when both windows are empty, `true` is returned.

Both `words1` and `words2` are treated as one contiguous bit string in which the 
least-significant bit of the lowest-indexed word comes first, with the word width set by 
the element type at `8*sizeof(T)` bits. Every bit beyond the capacity of a string reads 
as zero, so the boundaries of the windows may extend past the respective bit-index 
boundaries of the strings.
"""
function compareBits(words1::AbstractVector{T}, words2::AbstractVector{T}, 
                     bitWindow1::UnitRange{Int}, 
                     bitWindow2::UnitRange{Int}=bitWindow1) where {T<:BitUInteger}
    windowSize = length(bitWindow1)
    if windowSize != length(bitWindow2)
        throw(ArgumentError("`bitWindow1` and `bitWindow2` must have the same length."))
    end

    iStart1, iFinal1 = first(bitWindow1), last(bitWindow1)
    iStart2 = first(bitWindow2)

    for (str, iStart) in zip(("1", "2"), (iStart1, iStart2))
        if iStart <= 0
            throw(DomainError(iStart, "`first(bitWindow$str)` must be positive."))
        end
    end

    iszero(windowSize) && (return true)

    nBitPerWord = 8 * sizeof(T)
    nWord1 = length(words1)
    nWord2 = length(words2)

    #> Every bit beyond the capacity of a word buffer reads as zero
    (iStart1 > nBitPerWord*nWord1 && iStart2 > nBitPerWord*nWord2) && (return true)

    wordIdxLo, bitPosLo = fldmod1(iStart1, nBitPerWord) #> Word-level window of `words1`
    wordIdxHi, bitPosHi = fldmod1(iFinal1, nBitPerWord)
    wordShift, bitOffset = fldmod(iStart2 - iStart1, nBitPerWord) #> bitOffset >= 0
    #>> bitIdx2 = bitIdx1 + wordShift * nBitPerWord + bitOffset

    maskLo = typemax(T) << (bitPosLo - 1)           #> Drops the bits below the window
    maskHi = typemax(T) >> (nBitPerWord - bitPosHi) #> Drops the bits above the window

    #> Past this word index in `words1`, both buffers only read as zero
    wordIdxMax = min(wordIdxHi, max(nWord1, nWord2 - wordShift))

    @inbounds for i in wordIdxLo:wordIdxMax
        j = i + wordShift
        piece1   = (1 <= i <= nWord1) ? words1[begin+i-1] : zero(T)
        piece2Lo = (1 <= j <= nWord2) ? words2[begin+j-1] : zero(T)
        piece2 = if iszero(bitOffset) #> Word-by-word aligned case
            piece2Lo
        else
            piece2Hi = (1 <= (j + 1) <= nWord2) ? words2[begin+j] : zero(T)
            alignWords(bitOffset, piece2Lo, piece2Hi)
        end

        diff = piece1 ⊻ piece2
        i == wordIdxLo && (diff &= maskLo)
        i == wordIdxHi && (diff &= maskHi)
        iszero(diff) || (return false)
    end

    true
end


"""
    compareSites(pStr1::PauliStr, pStr2::PauliStr; startSite::Integer=1, 
                 finalSite::Integer=max( countSites(pStr1), countSites(pStr2) )) -> 
    Bool

Return whether `pStr1` and `pStr2` carry the same single-site Pauli operator on every site 
in `startSite:finalSite`, ignoring the phases of both [`PauliStr`](@ref). For any site 
beyond the explicit site count ([`countSites`](@ref)) of either string, the operator in the 
string on that site is considered to be the identity. By default, `finalSite` is the 
larger explicit site count of the two strings, so the comparison covers every site on which 
either string explicitly acts. `startSite` must be positive; when `startSite > finalSite`, 
no site is compared and `true` is returned.

# Examples
```jldoctest
julia> compareSites(pauli"XX", pauli"-XXIIX")
false

julia> compareSites(pauli"XX", pauli"-XXIIX", finalSite=2)
true

julia> compareSites(pauli"XX", pauli"-XXIIX", finalSite=4, startSite=3)
true
```
"""
function compareSites(pStr1::PauliStr, pStr2::PauliStr; startSite::Integer=1, 
                      finalSite::Integer=max( countSites(pStr1), countSites(pStr2) ))
    startSiteInt = toBitIntData(startSite, :startSite)
    finalSiteInt = toBitIntData(finalSite, :finalSite)
    startSiteInt > 0 || throw(DomainError(startSite, "`startSite` must be positive."))

    if startSiteInt == 1 && finalSiteInt >= max(countSites(pStr1), countSites(pStr2))
        return iszero(compareSiteWords(pStr1, pStr2))
    end

    siteWindow = startSiteInt:finalSiteInt
    compareBits(pStr1.x, pStr2.x, siteWindow) || (return false)
    compareBits(pStr1.z, pStr2.z, siteWindow)
end


#> Compare site words in lexicographic order, ignoring phases and trailing 
#> identity sites. Both strings must be sanitized (see `sanitize!`).
function compareSiteWords(a::PauliStr, b::PauliStr)
    for i in 1:max(length(a.x), length(b.x))
        ax = get(a.x, firstindex(a.x)+i-1, zero(UInt))
        bx = get(b.x, firstindex(b.x)+i-1, zero(UInt))
        ax == bx || (return cmp(ax, bx))
        az = get(a.z, firstindex(a.z)+i-1, zero(UInt))
        bz = get(b.z, firstindex(b.z)+i-1, zero(UInt))
        az == bz || (return cmp(az, bz))
    end
    0
end


"""
    isHermitian(op::PauliStr) -> Bool

    isHermitian(op::PauliSum) -> Bool

Return whether the operator represented by `op` equals its Hermitian adjoint (see 
[`$(toAdjoint|>repr)`](@ref)). A `PauliStr` is Hermitian if and only if its phase is real.

For `op::PauliSum{T}`, let ``c_i`` be the stored coefficient of term ``i`` and ``p_i`` 
the phase of its string. For each distinct string ``\\hat{P}`` in `op` after removing 
phases and trailing identity sites, let ``T(\\hat{P}, \\mathtt{op})`` be the subset that 
contains all indices whose strings reduce to ``\\hat{P}``. For finite coefficients, `op` is 
Hermitian if and only if every such subset satisfies
```math
\\sum_{i \\in T(\\hat{P}, \\mathtt{op})} \\operatorname{Im}(p_i c_i) = 0.
```

# Verification of mergeable terms
Two terms are mergeable if their strings agree up to phases and trailing identity sites. 
The zero-sum criterion applies to each maximal subset of mergeable terms, including 
singletons. It is exact for the stored values, including floating-point values. Neither 
the real nor the imaginary sum has to fit in `T`. A NaN in either component of any 
coefficient or an infinite imaginary contribution gives `false`. An infinite real part 
after including the phase does not affect the zero-sum criterion.

For `op::PauliSum{BigFloat}`, this function keeps the MPFR exponent range fixed throughout 
the call. Every finite nonzero imaginary contribution must lie within that range; an 
out-of-range contribution can raise a `DomainError`.

For custom binary floating-point types, testing exact cancellation may require 
base-two `exponent` and `precision`, exact scaling by `ldexp` to extract the integer 
significand, and exact conversion of that integer to `BigInt`.

# Comparison with the operator adjoint
Suppose [`isCanonical(op, true)`](@ref `isCanonical`) returns `true`, so that `op` is in 
the simplified form and is sanitized. If the conjugate of every stored coefficient is 
representable in `Complex{T}`, `isHermitian(op)` is equivalent to `op == op'`. In 
particular, both expressions return `false` if any coefficient contains a NaN.

If negating the imaginary part of a stored coefficient in `T` would cause integer 
overflow, `isHermitian(op)` returns `false` for such a simplified sum and `op'` throws 
an `OverflowError`.

# Examples
```jldoctest
julia> h = PauliSum([pauli"X", pauli"Z"], [1.0 + im, 1.0 - im]);

julia> isHermitian(h)
false

julia> fill!(h.str, pauli"X");

julia> isHermitian(h)
true
```
"""
function isHermitian(op::PauliStr)
    (op.phase != posImg) && (op.phase != negImg)
end

function isHermitian(op::PauliSum{T}) where {T<:SignedReal}
    for (i, (s, c)) in enumerate(zip(op.str, op.coeff))
        isnan(c) && (return false)
        iszero(isHermitian(s) ? imag(c) : real(c)) && continue

        #> The first nonzero contribution needs a matching string to cancel it
        for j in (i+1):countStrings(op)
            t = op.str[begin+j-1]
            iszero(compareSiteWords(s, t)) && (return checkImaginarySums(op, i))
        end

        return false
    end
    true
end


#> Return whether the imaginary contributions in `op` from term `start` onward sum to 
#> zero for each distinct string. Earlier terms must contribute zero. Promote before 
#> negation to handle `typemin(T)`. For exact inputs, choose the accumulator from the 
#> original type. Even `typemax(Int)` contributions of magnitude 2^63 fit in Int128.
function checkImaginarySums(op::PauliSum{T}, start::Int=1) where {T<:SignedReal}
    W = T <: AbstractFloat ? T : getExactSumType(T)
    #> Check contributions before negation and share the limits across groups
    limits = T === BigFloat ? getBigFloatExponentRange() : nothing
    terms = Tuple{PauliStr, W}[]
    for i in start:countStrings(op)
        s, c = op.str[begin+i-1], op.coeff[begin+i-1]
        y = isHermitian(s) ? imag(c) : real(c)
        (isnan(c) || !isfinite(y)) && (return false)
        iszero(y) && continue
        if T === BigFloat && !(exponent(y) in limits)
            throw(DomainError(exponent(y), "Exponent outside $limits."))
        end
        x = condNeg(convert(W, y), s.phase == negRea || s.phase == negImg)
        #> Discard adjacent opposite contributions before sorting
        if !isempty(terms)
            t, z = last(terms)
            if iszero(compareSiteWords(s, t)) && checkNeg(x, z)
                pop!(terms)
                continue
            end
        end
        push!(terms, (s, x))
    end

    sort!(terms, by=first, lt=(a, b)->compareSiteWords(a, b) < 0)
    i = 1
    while i <= length(terms)
        j = i + 1
        s = first(terms[begin+i-1])
        while j <= length(terms) && iszero(compareSiteWords(s, first(terms[begin+j-1])))
            j += 1
        end
        j == i + 1 && (return false)
        group = @view terms[begin+i-1:begin+j-2]
        cancels = if length(group) == 2
            checkNeg(last(group[begin]), last(group[end]))
        elseif T === BigFloat
            isSumZero(last, T, group, limits)
        elseif T <: AbstractFloat
            isSumZero(last, T, group)
        else
            #> Each entry already has the exact sum type for the original input
            iszero(sum(last, group))
        end
        cancels || (return false)
        i = j
    end
    true
end


"""
    isIdentity(op::PauliStr) -> Bool

    isIdentity(op::PauliSum) -> Bool

Return `true` if the operator represented by `op` is the identity operator (on its 
explicit site count). In particular, the zero operator (e.g., an empty `PauliSum`) is not 
considered an identity operator, while the zero-site `PauliStr` (i.e., `PauliStr()`), as 
the multiplicative unit, is considered an identity operator. The judgment is exact, so an 
operator that is an identity in exact arithmetic can fail the test if its 
coefficients carry floating-point rounding residues.

# Verification of mergeable terms
When `op::PauliSum{T}` has mergeable terms (hence it's not in the canonical form) and 
`T` is an exact core data type (e.g., `Int` or `Rational{Int}`), a canonical-form copy of 
`op` is constructed for verification (following the overflow checking policy of 
`PauliSum`). In contrast, the terms in `op::PauliSum{<:AbstractFloat}` are never merged for 
the verification; to have such an `op` verified with its terms merged, canonicalize it 
first (e.g., via `PauliSum(op)`).
"""
function isIdentity(op::PauliStr)
    #> `all` returns `true` for empty collections
    all(iszero, op.x) && all(iszero, op.z) && isequal(op.phase, posRea)
end

function isIdentity(op::PauliSum)
    nTerm = countStrings(op)
    if nTerm == 0
        false
    elseif nTerm == 1 && isIdentity(first(op.str))
        isone(first(op.coeff))
    else #> The canonical-form rebuild can throw, and is only relied on when it is exact
        isCan, opLocal = toExactCanonicalForm(op, true)
        isCan && (isone∘countStrings)(opLocal) && isIdentity(first(opLocal.str)) && 
        isone(first(opLocal.coeff))
    end
end


"""
    toPauliStr(op::PauliSum, fallbackStr::Union{Missing, PauliStr}=missing) -> PauliStr

Convert `op` into an equal `PauliStr`. The conversion is possible if and only if `op` 
stores exactly one Pauli string whose coefficient is exactly `1`, `-1`, `im`, or `-im`, 
which is folded into the phase of the returned string. When the conversion is impossible, 
an error identifying the violated condition is thrown if `fallbackStr` is `missing` (the 
default); otherwise `fallbackStr` is returned instead. The result does not reference any 
data in `op`.
"""
function toPauliStr(op::PauliSum, fallbackStr::MissingOr{PauliStr}=missing)
    explicitError = ismissing(fallbackStr)

    if !isone(length(op.str))
        if explicitError
            throw(ArgumentError("`op` must store exactly one term."))
        else
            return fallbackStr
        end
    end

    str = first(op.str)
    coeff = first(op.coeff)

    phase = if coeff == 1
        posRea
    elseif coeff == -1
        negRea
    elseif coeff == im
        posImg
    elseif coeff == -im
        negImg
    elseif explicitError
        throw(ArgumentError("The only `PauliStr` stored in `op` must carry a coefficient "*
                            "of exactly `1`, `-1`, `im`, or `-im`, not `$coeff`."))
    else
        return fallbackStr
    end

    mul(str, phase)
end

"""
    toPauliStr(code::AbstractVector{<:Integer}, phase::PhaseFactor, 
               fallbackStr::Union{Missing, PauliStr}=missing) -> PauliStr

Convert a `code` where each element can represent the two-bit code of a 
[`PauliSym`](@ref) (`$(Int(symI)) => symI`, `$(Int(symZ)) => symZ`, `$(Int(symX)) => symX`, 
`$(Int(symY)) => symY`) to a `PauliStr` with `phase::`[`PhaseFactor`](@ref). When the 
conversion is impossible, an error identifying the violated condition is thrown if 
`fallbackStr` is `missing` (the default); otherwise `fallbackStr` is returned instead.
"""
function toPauliStr(code::AbstractVector{<:Integer}, phase::PhaseFactor, 
                    fallbackStr::MissingOr{PauliStr}=missing)
    valPool = map(UInt8, instances(PauliSym))

    for (i, val) in enumerate(code)
        if !(val in valPool)
            ismissing(fallbackStr) || (return fallbackStr)
            throw(ArgumentError("`code[begin+$i-1]=$val` does not evaluate to one of "*
                                "the valid integer codes for `PauliSym`: `$valPool`."))
        end
    end

    PauliStr([genPauliSym(val) for val in code], phase)
end

"""
    toPauliStr(str::AbstractString, fallbackStr::Union{Missing, PauliStr}=missing) -> 
    PauliStr

Parse `str` as a `PauliStr`. For `str` to be a valid string, it should be an optionally 
empty phase marker concatenated with a string of Pauli characters, each representing one of 
the four single-site Pauli operators (`'I'` ``\\mapsto \\hat{I}``, 
`'Z'` ``\\mapsto \\hat{Z}``, `'X'` ``\\mapsto \\hat{X}``, `'Y'` ``\\mapsto \\hat{Y}``). The 
phase marker should be a prefix string equal to one of the valid markers: 
$(join(("`\"$s\"`" for s in CONSTVAR!!phaseMarkers), ", ")). When `str` is not a valid 
string to be fully parsed, an error identifying the violated condition is thrown if 
`fallbackStr` is `missing` (the default); otherwise `fallbackStr` is returned instead.

This method is effectively an inverse mapping to 
[`toString(::PauliStr, denseString=true)`](@ref `toString(::PauliStr)`):
```jldoctest
julia> let str=pauli"-XIZX"; toPauliStr(toString(str, denseString=true)) == str end
true
```

!!! info
    The parsing is case-sensitive: all Pauli characters must be uppercase, and the 
    lowercase letter `'i'` is always parsed as the imaginary unit of the phase marker.
"""
function toPauliStr(str::AbstractString, fallbackStr::MissingOr{PauliStr}=missing)
    scope = in(CONSTVAR!!pauliChars)
    iStartBody = something(findfirst(scope, str), ncodeunits(str)+1)
    head = SubString(str, firstindex(str), prevind(str, iStartBody))

    if !(head in CONSTVAR!!phaseMarkers)
        ismissing(fallbackStr) || (return fallbackStr)
        throw(ArgumentError("`str=\"$str\"` does not start with a valid phase marker."))
    end

    body = SubString(str, iStartBody)
    offset = findfirst(!scope, body)

    if offset !== nothing
        ismissing(fallbackStr) || (return fallbackStr)
        chr = body[offset]
        invalidIdx = offset + iStartBody - 1
        throw(ArgumentError("`str[$(invalidIdx)]=\'$chr\'` is an invalid character."))
    end

    PauliStr([genPauliSym(c) for c in body], toPhase(head))
end


"""
    sumCoeffs(selector::F, h::PauliSum{T}, ::Type{R}=T; checkForm::Bool=true
              ) where {F<:$AbstractCallable, T<:SignedReal, R<:SignedReal} -> 
    Complex{R}

    sumCoeffs(h::PauliSum{T}, ::Type{R}=T; checkForm::Bool=true
              ) where {T<:SignedReal, R<:SignedReal} -> 
    Complex{R}

Return the sum (as a `Complex{R}`) of the coefficients of every term in `h` that satisfies 
`selector(term) == true`. `selector` is a callable that `sumCoeffs` invokes while scanning 
through all terms in `h`; it must have the following method signature:

    selector(term::Pair{PauliStr, Complex{T}}) where {T<:SignedReal} -> Bool

where `term.first` directly refers to a [`PauliStr`](@ref) stored in `h` (i.e., no data 
copying) with `term.second` being its associated coefficient. Omitting `selector` (i.e., 
the second method signature) automatically selects every term of `h`. If no term is 
selected, `zero(Complex{R})` is returned. `R` is subject to the same restriction as the 
core data type of any [`PauliSum`](@ref) instance and defaults to that of `h`.

The accumulation uses complex coefficients with component type `promote_type(R, T)` when
`R` and `T` are both exact or both floating-point, and `T` otherwise. The result is
converted to `Complex{R}` only once at the end.
For floating-point precisions, the selected coefficients are accumulated via 
[Neumaier summation](https://doi.org/10.1002/zamm.19740540106), following the term order of 
`h`. A single selected coefficient retains its stored precision subject to conversion.
When accumulating two or more coefficients in `Complex{BigFloat}`, each component is 
rounded to the working precision before summation, and input rounding is excluded from 
compensation. Conversion of a rational component to `BigFloat` rounds its exact value once.
For exact coefficient types (e.g., `Rational`), the accumulation is carried out by exact 
addition with overflow checking.

With `checkForm=true` (the default), [`isCanonical(h)`](@ref `isCanonical`) must return 
`true`. For such an `h`, `PauliSum(h)` only removes terms with zero coefficients. If all 
coefficients are finite and `T<:$IEEE754Float`, then 
`sumCoeffs(h) == sumCoeffs(PauliSum(h))` holds under Julia's default floating-point 
settings.

# Examples
```jldoctest
julia> h = PauliSum([pauli"XI", pauli"YY", pauli"ZI", pauli"IZ"], [1e16, 5.0, 1.0, -1e16]);

julia> sumCoeffs(h) #> Naive left-to-right accumulation would return 5.0
6.0 + 0.0im

julia> sumCoeffs(term->countWeight(term.first) < 2, h) #> Weight-1 terms: 1.0 + 1e16 - 1e16
1.0 + 0.0im
```

!!! note "Effect of zero coefficients on the sum"
    Selected zero coefficients count as summands. Thus, removing terms with zero 
    coefficients may change the sign of a zero-valued real or imaginary component of the 
    final coefficient sum returned by this function.

    For `BigFloat`, removing zero-coefficient terms can even leave a single coefficient 
    that retains its stored value instead of being rounded to the working precision, so the 
    value of the sum may subsequently change.
"""
function sumCoeffs(selector::F, h::PauliSum{T}, ::Type{R}=T; checkForm::Bool=true
                   ) where {F<:AbstractCallable, T<:SignedReal, R<:SignedReal}
    checkCoreDataTypeForPauliSum(R, :R) #> First ensure that `R` is a valid core data type
    accuT = (complex∘extendType)(R, T)
    checkPauliOpForm(h, checkForm)
    nTerm = countStrings(h)
    scope = (i for i in 1:nTerm if selector(h.str[begin+i-1] => h.coeff[begin+i-1])::Bool)
    total = neumaierSum(i->h.coeff[begin+i-1], accuT, scope)
    accurateConvert(Complex{R}, total)
end

sumCoeffs(h::PauliSum{T}, ::Type{R}=T; checkForm::Bool=true
          ) where {T<:SignedReal, R<:SignedReal} = 
sumCoeffs(_->true, h, R; checkForm)


function checkFinitePauliCoeffs(op::T, opName::Symbol, explicitError::Bool=true
                                ) where {T<:PauliStrOrSum}
    if T <: PauliSum
        if !all(isfinite, op.coeff)
            if explicitError
                throw(ArgumentError("`($opName)::$T` contains at least one term with a "*
                                    "non-finite coefficient."))
            else
                return false
            end
        end
    end

    true
end


#> An internal quick check of if `op` is an explicit zero operator. Thus, it does not 
#> perform any canonicalization and should be used only in assistive fast-path checking.
isExplicitZeroOp(::PauliStr) = false

isExplicitZeroOp(op::PauliSum) = all(iszero, op.coeff)
