import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.predict import load_model, predict

st.title('🛒 Online Shopper Purchase Prediction')
st.write('Predict whether a browsing session is likely to end in a purchase.')


@st.cache_resource
def get_model():
    return load_model()


model = get_model()


def reset():
    st.session_state.clear()


row = {}
for name in ['Administrative', 'Informational', 'ProductRelated']:
    row[name] = st.number_input(f'{name} pages', 0, 1000, 0, key=name)
    row[name + '_Duration'] = st.number_input(
        f'{name} time (seconds)', 0.0, 100000.0, 0.0, key=name + '_time')

row['BounceRates'] = st.slider('Bounce rate', 0.0, 0.2, 0.02, key='bounce')
row['ExitRates'] = st.slider('Exit rate', 0.0, 0.2, 0.04, key='exit')
row['SpecialDay'] = st.slider('Special day closeness', 0.0, 1.0, 0.0, 0.2, key='special')
row['Month'] = st.selectbox('Month', ['Feb', 'Mar', 'May', 'Jun', 'Jul',
                                      'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], key='month')
for name, top in [('OperatingSystems', 8), ('Browser', 13),
                  ('Region', 9), ('TrafficType', 20)]:
    row[name] = st.selectbox(f'{name} code', list(range(1, top + 1)), key=name)
row['VisitorType'] = st.selectbox(
    'Visitor type', ['Returning_Visitor', 'New_Visitor', 'Other'], key='visitor')
row['Weekend'] = st.checkbox('Weekend visit', key='weekend')

if st.button('Predict'):
    bad = [n for n in ['Administrative', 'Informational', 'ProductRelated']
           if row[n] == 0 and row[n + '_Duration'] > 0]
    if bad:
        st.error('Time must be 0 when pages are 0: ' + ', '.join(bad))
    else:
        label, probability = predict(model, row)
        if label == 1:
            st.success('Purchase likely')
        else:
            st.warning('Purchase unlikely')
        st.metric('Model purchase score', f'{probability:.1%}')

st.button('Reset', on_click=reset)

with st.expander('Model performance'):
    st.write('Final model: Random Forest')
    st.dataframe(pd.read_csv(ROOT / 'models' / 'results.csv').round(3))