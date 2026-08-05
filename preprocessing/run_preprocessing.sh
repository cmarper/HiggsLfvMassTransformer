for file in /eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/TTto2L2Nu/*.root; do
    echo "Processing $file"
    python3 semi_leptonic_lfv.py --input "$file" --pairType mu_tauh
done
